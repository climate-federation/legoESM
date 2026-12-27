"""Recipes that reproduce another ocean model state their schemes themselves."""
import ast
from pathlib import Path

import pytest

import legoesm.ocean.fidelity as fidelity
from legoesm.ocean.fidelity import reference_config
from legoesm.ocean.fidelity.reference_config import reference_ocean_config
from legoesm.ocean.state import LatLonCGridOceanConfig


def _value(config, field):
    return getattr(config.barotropic if hasattr(config.barotropic, field) else config, field)


def test_recipes_keep_what_they_were_matched_with():
    config, own = reference_ocean_config(), LatLonCGridOceanConfig()
    for field, value in reference_config._MATCHED_WITH.items():
        assert _value(config, field) == value
        assert _value(own, field) != value, f"{field}: the model's default again, drop it"
    assert reference_ocean_config(pgf_quadrature="trapezoid").pgf_quadrature == "trapezoid"
    with pytest.raises(TypeError):
        reference_ocean_config(no_such_field=1)


def test_no_recipe_builds_its_configuration_past_it():
    """Every ``from_flat`` of the package's recipes goes through the helper."""
    folder = Path(fidelity.__file__).parent
    direct = [
        f"{path.name}:{node.lineno}" for path in sorted(folder.glob("*_recipe.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) in (
            "LatLonCGridOceanConfig", "LatLonCGridOceanConfig.from_flat")]
    assert not direct, direct
    assert len([p for p in folder.glob("*_recipe.py")
                if "reference_ocean_config(" in p.read_text()]) >= 10
