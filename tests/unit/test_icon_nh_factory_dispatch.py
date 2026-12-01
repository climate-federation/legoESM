"""Driver / registry wiring of the ICON-NH dycore (``icon_nh``)."""

from __future__ import annotations

import jax
import pytest

jax.config.update("jax_enable_x64", True)


def _config(**dc):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=10),
        dycore=DycoreConfig(model_type="nonhydrostatic", discretization="icon", dt=300.0, **dc))


def test_registry_and_tables():
    from legoesm.atmosphere.dynamics import (
        _AXIS_TO_SOLVER, AVAILABLE_SOLVERS, DISCRETIZATION_OPTIONS, get_solver_class)
    from legoesm.atmosphere.dynamics.gcm.icon_nh import ICONNonhydrostaticModel
    from legoesm.driver.component_factory import _DRIVER_SUPPORTED
    assert "icon_nh" in AVAILABLE_SOLVERS and "icon" in DISCRETIZATION_OPTIONS
    assert _AXIS_TO_SOLVER[("nonhydrostatic", "icon")] == "icon_nh"
    assert _DRIVER_SUPPORTED[("nonhydrostatic", "icon", "mpas")] == "icon_nh"
    assert get_solver_class("icon_nh") is ICONNonhydrostaticModel


def test_factory_builds_icon_model_and_refuses_fixer():
    from legoesm.atmosphere.dynamics.gcm.icon_nh import ICONNonhydrostaticModel
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(2)
    sigma = create_sigma_coordinate(10)
    model = create_atmosphere_dycore(_config(fix_mass=False, energy_fixer=False), mesh, sigma)
    assert isinstance(model, ICONNonhydrostaticModel)
    assert model.metrics.nlev == 10 and model.grid.n_cells == 320
    with pytest.raises(ValueError, match="no mass fixer"):
        create_atmosphere_dycore(_config(energy_fixer=False), mesh, sigma)
