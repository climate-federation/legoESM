"""Recipes that reproduce another ocean model state their schemes themselves."""
import ast
from pathlib import Path

import pytest

import legoesm.ocean.fidelity as fidelity
from legoesm.ocean.fidelity.reference_config import reference_ocean_config


def test_recipes_keep_what_they_were_matched_with():
    config = reference_ocean_config()
    assert (config.barotropic.barotropic_coriolis, config.barotropic.barotropic_diffusion_alpha,
            config.coriolis_baroclinic_operator, config.pgf_quadrature,
            config.frictional_heating) == (
                "avg", 0.01, "four_point", "cell_integral", False)
    # Not pinned: the step centred in time, which makes no energy, is for recipes too.
    assert config.coriolis_time_scheme == "trapezoidal_step"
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
