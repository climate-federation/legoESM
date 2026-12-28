"""Retired atmosphere solvers (user decision 2026-12-01: the cube ATMOSPHERE
is FV3 duo only -- FV3DuoDynamicsModel, wrapped by FV3DuoColumnModel).

No driver / factory / solver-catalogue route and no atmosphere-matrix source
may build a RETIRED_ATMOSPHERE registry class as the atmosphere dycore (the
classes may remain as cube-OCEAN barotropic internals).  The tier-2 shim
also records every stepped core, and dycore_gate.identity_failures fails a
matrix case that steps a retired one.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

from tests.dycore_gate.registry import DRIVER_ROWS, GATED, REGISTRY, RETIRED
from tests.dycore_gate.test_registry import (
    DRIVER_SOURCES,
    MATRIX_SOURCES,
    _driver_imported_dycores,
)

REPO = Path(__file__).resolve().parents[2]
RETIRED_KEYS = {k for k, e in REGISTRY.items() if e.status == RETIRED}
RETIRED_SHORT = {k.rsplit(".", 1)[1] for k in RETIRED_KEYS}
FV3_DUO = "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel"


def _names_used(paths) -> set[str]:
    """Every Name / Attribute / imported symbol in ``paths`` (AST)."""
    used = set()
    for path in paths:
        for node in ast.walk(ast.parse(Path(path).read_text())):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.alias):
                used.add(node.name.rsplit(".", 1)[-1])
    return used


def test_the_cube_solvers_are_retired():
    assert RETIRED_SHORT == {"CDGridShallowWaterModel",
                             "FV3FBShallowWaterModel",
                             "FV3EdgeShallowWaterModel"}


def test_driver_rows_never_build_a_retired_solver():
    bad = {row: key for row, (key, _) in DRIVER_ROWS.items()
           if key in RETIRED_KEYS}
    assert not bad, bad


def test_solver_catalogues_never_list_a_retired_solver():
    from legoesm.atmosphere import dynamics

    from legoesm.supported_matrix import SUPPORTED_MATRIX
    listed = {f"{e.module}.{e.class_name}" for e in SUPPORTED_MATRIX}
    assert not listed & RETIRED_KEYS
    # the name -> class table behind create_dycore / get_solver_class
    import inspect
    src = inspect.getsource(dynamics)
    assert not any(f'"{c}"' in src for c in RETIRED_SHORT), (
        "legoesm.atmosphere.dynamics still exports a retired solver")


def test_every_public_factory_solver_is_registered():
    """Every name ``create_dycore`` / ``get_solver_class`` resolves maps to a
    GATED or EXEMPT registry entry (a factory-only solver outside the
    discovery roots cannot slip past the gate)."""
    from legoesm.atmosphere import dynamics
    for name in dynamics.AVAILABLE_SOLVERS:
        cls = dynamics.get_solver_class(name)
        key = f"{cls.__module__}.{cls.__qualname__}"
        e = REGISTRY.get(key)
        assert e is not None and e.status in (GATED, "EXEMPT"), (name, key)


#: sha256[:16] of the public factory's routing code: a new construction
#: branch in ``create_dycore`` / ``get_solver_class`` (another class, a
#: specialised product for some name) is a reviewed gate change
FROZEN_PUBLIC_FACTORY_SOURCE = {
    "legoesm.dycore_factory.create_dycore": "35f03a707310d4f1",
    "legoesm.atmosphere.dynamics.get_solver_class": "2f9014a4f4e524ee",
}


#: sha256[:16] over the source of ``create_atmosphere_dycore`` and every
#: helper in its module it reaches (the production scheme-selection path:
#: a new resolution- or coordinate-dependent dispatch is a reviewed change)
#: re-bound 2026-12-13 (#2756): the path only gained the microphysics
#: water declaration (condensate_mass_species / _slots) passed into the
#: same configs; no new dispatch (products re-checked in
#: test_factory_products, config digests re-bound in test_budget_freeze)
#: re-bound again 2026-12-13 (#2755 SPEEDY): one new branch for the
#: ("hydrostatic", "speedy", "gaussian") row building
#: SpeedyPrimitiveEquationModel (refuses the mass fixer, the column lane,
#: an integrator choice and the unread diffusion scales); no other change
#: re-bound 2026-12-14 (merge of main 78192ab4e4, #2754 ICON-NH): one new
#: branch for the ("nonhydrostatic", "icon", "mpas") row building
#: ICONNonhydrostaticModel (refuses a mass fixer, the energy fixer, the
#: integrator choice and the unread diffusion scales; moist-lane
#: refusals); every other row's product is unchanged (test_factory_products)
# Main 9d3f5f8039 (2026-12-18) forwards w_limiter_heat_return to FV3 and
# ps_del4_t_ref_K to MPAS through the existing dispatch branches. Product
# identities/configs remain independently gated by test_factory_products.
# Main 74fd0eda09 (2026-12-18, #2832): nu_del4_ps is multiplied by the new
# mpas_ps_hyperdiff_scale, 1.0 by default; no other factory change.
# Main f8e60a3771 (2026-12-18, #2911): the FV3 column model passes
# convection=config.convection to moisture_registry_for; no other change.
# Main dd80ec00fe (2026-12-19): MPAS hydrostatic 'auto' builds as83 (owner
# decision, #2977); the MPAS sponge base is 0 (off) by default; ICON takes
# terrain and ERA5 starts. Solver selection is unchanged.
# Round 3: #3012 option-only physics helpers/hail/omega/liquid width and
# #2968 ICON sedimentation-flux refusal; existing dry dispatch unchanged.
# Main #3040 (2026-12-22): the NH MPAS branch forwards energy_fixer and
# _ENERGY_FIXER_SOLVERS / refuse_unwired_energy_fixer admit
# "mpas_compressible_euler"; the freeze commit's component_factory.py
# hashes to dc76807602bca1f2 and that diff is the only change.
# 2026-12-26: main 1f9b8c0ce9 passes SPEEDY its condensate names and ICON its
# icon_tmx turbulence; here the FV3 cube accepts fp32 (and refuses mixed), the
# plane sub-steps the horizontal acoustic terms, and the NH MPAS / spectral
# cores are refused by name. Solver selection is unchanged.
# 2026-12-27: main forwards three MPAS transport options and moved two helpers;
# the spectral core's inert p_floor is gone. Solver selection is unchanged.
# 2026-12-28: main sizes the SFNO network to the experiment's levels. Solver
# selection is unchanged.  Main 8ea6a291c2 asks FV3 for its pressure velocity
# with Thompson microphysics too (needs_host_omega); no other change.
FROZEN_DRIVER_FACTORY_SOURCE = "5ba8aa03e9f0eb5b"


def driver_factory_source_hash() -> str:
    import hashlib
    import inspect as _inspect

    from legoesm.driver.component_factory import create_atmosphere_dycore as f

    from scripts.matrix.conservation_probes import reachable_functions
    fns = [g for g in reachable_functions(f) if g.__module__ == f.__module__]
    src = "".join(sorted(f"{g.__qualname__}\n{_inspect.getsource(g)}"
                         for g in fns))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def test_driver_factory_selection_path_is_the_reviewed_one():
    got = driver_factory_source_hash()
    assert got == FROZEN_DRIVER_FACTORY_SOURCE, (
        f"create_atmosphere_dycore's scheme-selection path changed ({got}): "
        f"verify the products (test_factory_products), then update the freeze")


def test_public_factory_routing_code_is_the_reviewed_one():
    import hashlib
    import inspect as _inspect

    from legoesm.atmosphere.dynamics import get_solver_class

    from legoesm.dycore_factory import create_dycore
    for f in (create_dycore, get_solver_class):
        key = f"{f.__module__}.{f.__qualname__}"
        got = hashlib.sha256(_inspect.getsource(f).encode()).hexdigest()[:16]
        assert got == FROZEN_PUBLIC_FACTORY_SOURCE[key], (
            f"{key} routing changed ({got}): verify every advertised name "
            f"still builds the registered class, then update the freeze")


def test_public_factory_routes_are_plain_classes():
    """``create_dycore(name)`` builds ``factory(*args)``: for every advertised
    built-in name the factory is the registered CLASS itself (no routing
    function that could return another solver), and no registry/plugin
    override shadows a built-in name."""
    import inspect as _inspect

    from legoesm.atmosphere import dynamics
    from legoesm.registry import DYCORE_REGISTRY, UnknownRegistryEntryError
    for name in dynamics.AVAILABLE_SOLVERS:
        try:
            DYCORE_REGISTRY.get(name)
        except UnknownRegistryEntryError:
            pass
        else:
            raise AssertionError(f"{name}: a registry override shadows the "
                                 f"built-in solver")
        cls = dynamics.get_solver_class(name)
        assert _inspect.isclass(cls), (name, cls)
        assert "__new__" not in vars(cls), (name, "custom __new__ can re-route")


def test_create_dycore_refuses_every_retired_solver():
    import pytest
    from legoesm.atmosphere.dynamics import AVAILABLE_SOLVERS

    from legoesm.dycore_factory import create_dycore
    for name in AVAILABLE_SOLVERS:
        mod = importlib.import_module("legoesm.atmosphere.dynamics")
        cls = mod.get_solver_class(name)
        assert f"{cls.__module__}.{cls.__qualname__}" not in RETIRED_KEYS, name
    for name in ("cdgrid_shallow_water", "fv_shallow_water", "shallow_water"):
        with pytest.raises(ValueError, match="Retired"):
            create_dycore(name)


def test_driver_never_imports_or_constructs_a_retired_solver():
    assert not _driver_imported_dycores(DRIVER_SOURCES) & RETIRED_KEYS
    used = _names_used(DRIVER_SOURCES + [REPO / "src/legoesm/dycore_factory.py"])
    assert not used & RETIRED_SHORT, sorted(used & RETIRED_SHORT)


def test_atmosphere_matrix_never_references_a_retired_solver():
    used = _names_used(MATRIX_SOURCES)
    assert not used & RETIRED_SHORT, sorted(used & RETIRED_SHORT)
    # renamed re-exports resolve to the defining class
    assert not _driver_imported_dycores(list(MATRIX_SOURCES)) & RETIRED_KEYS


def test_cube_atmosphere_gate_is_duo_only():
    """Every GATED cube-atmosphere entry (and so every cube sw/pe/nh probe)
    is the FV3 duo core or its SW stepper function."""
    duo = {FV3_DUO, "legoesm.core.fv3_duo_stepper.advance_duo_outer_step"}
    cube = {k for k, e in REGISTRY.items()
            if e.status == GATED and e.matrix_grid == "cubed_sphere"}
    assert cube == duo, cube
    # and every cube driver row builds the duo core
    for row, (key, _) in DRIVER_ROWS.items():
        if row[2] == "cubed_sphere":
            assert key == FV3_DUO, (row, key)
    for k, e in REGISTRY.items():
        if e.status != GATED:
            continue
        for names in e.probes.values():
            for p in names:
                if p.endswith("_cubed_sphere") and not p.startswith("ocean_"):
                    assert k in duo, (p, k)


def test_planted_retired_reference_is_seen(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("from legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid "
                 "import FV3EdgeShallowWaterModel as M\nm = M(grid)\n")
    assert "FV3EdgeShallowWaterModel" in _names_used([f])
    assert _driver_imported_dycores([f]) & RETIRED_KEYS
