"""No script reads a config group from something that has none.

The lat-lon ocean config keeps options in groups (``cfg.barotropic.barotropic_solver``);
the parsed command line and the MPAS ocean config do not (``args.barotropic_solver``,
``cfg.barotropic_solver``).  A rename that turned the one into the other left scripts that
stopped at once with an AttributeError.  Only names assigned in the function itself (and
``args``) are judged; a config handed in as a parameter is not.
"""
from __future__ import annotations

import ast
from pathlib import Path

from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.state import LatLonCGridOceanConfig

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _groups(cfg) -> set[str]:
    return {name for name, default in cfg._field_defaults.items() if hasattr(default, "_fields")}


_LATLON, _MPAS = _groups(LatLonCGridOceanConfig), _groups(MPASOceanConfig)


def _wrong_reads(source: str) -> list[str]:
    """``x.<group>.<attribute>`` where x holds ``parse_args()`` or an MPAS config, per function."""
    tree, found = ast.parse(source), set()
    for scope in [tree] + [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        nodes, wrong, other = list(ast.walk(scope)), {"args": _LATLON | _MPAS}, set()
        if scope is not tree:                # the parameters of functions inside this one
            other = {n.arg for n in nodes if isinstance(n, ast.arg)} - {
                n.arg for n in ast.walk(scope.args) if isinstance(n, ast.arg)}
        for n in nodes:
            if not (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)):
                continue
            made_by = getattr(n.value.func, "attr", getattr(n.value.func, "id", ""))
            for t in n.targets:
                if isinstance(t, ast.Name) and made_by == "parse_args":
                    wrong[t.id] = _LATLON | _MPAS
                elif isinstance(t, ast.Name) and scope is not tree and made_by.endswith(
                        ("MPASOceanConfig", "mpas_model_config")):
                    wrong[t.id] = _LATLON - _MPAS
                elif isinstance(t, ast.Name):
                    other.add(t.id)      # holds something else in another branch: no verdict
        found |= {(n.lineno, ast.unparse(n)) for n in nodes
                  if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)
                  and isinstance(n.value.value, ast.Name) and n.value.attr in wrong.get(n.value.value.id, ())
                  and n.value.value.id not in other}
    return [f"{line}: {text}" for line, text in sorted(found)]


def test_the_search_finds_the_mistake():
    assert "barotropic" in _LATLON - _MPAS
    assert _wrong_reads("o = p.parse_args()\nrun(o.barotropic.barotropic_solver)") == [
        "2: o.barotropic.barotropic_solver"]
    assert _wrong_reads("def f():\n    c = MPASOceanConfig()\n    print(c.barotropic.x)") == ["3: c.barotropic.x"]
    assert _wrong_reads("def f():\n    c = LatLonCGridOceanConfig()\n    print(c.barotropic.x)") == []
    assert _wrong_reads("def f():\n    c = MPASOceanConfig()\n    def g(c):\n        c.barotropic.x") == []
    assert _wrong_reads("def f(args):\n    args.barotropic.x") == ["2: args.barotropic.x"]
    assert _wrong_reads("def f():\n    c = MPASOceanConfig()\n    c = tripole()\n    print(c.barotropic.x)") == []


def test_no_script_reads_a_group_that_is_not_there():
    found = [f"{f.relative_to(_SCRIPTS)}:{r}" for f in sorted(_SCRIPTS.rglob("*.py"))
             for r in _wrong_reads(f.read_text(encoding="utf-8"))]
    assert not found, "\n".join(found)
