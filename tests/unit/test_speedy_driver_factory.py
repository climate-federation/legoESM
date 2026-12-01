"""Driver integration of the SPEEDY dycore: the factory row builds it, refuses
inert/forbidden settings, and the built model steps Held-Suarez."""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.driver.component_factory import (  # noqa: E402
    create_atmosphere_dycore, driver_solver_name, supported_matrix)
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig  # noqa: E402


def _cfg(**dc):
    base = dict(model_type="hydrostatic", discretization="speedy", dt=2400.0,
                fix_mass=False, energy_fixer=False)
    base.update(dc)
    return ExperimentConfig(grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8,
                                            vertical_coord="sigma"),
                            dycore=DycoreConfig(**base))


def test_row_advertised_and_resolved():
    rows = {(r["model_type"], r["discretization"], r["grid_type"]): r["solver"]
            for r in supported_matrix()}
    assert rows[("hydrostatic", "speedy", "gaussian")] == "speedy_primitive_equations"
    assert driver_solver_name(_cfg()) == "speedy_primitive_equations"
    from legoesm.atmosphere.dynamics import (
        AVAILABLE_SOLVERS, DISCRETIZATION_OPTIONS, resolve_solver_name)
    assert "speedy" in DISCRETIZATION_OPTIONS
    assert "speedy_primitive_equations" in AVAILABLE_SOLVERS
    assert resolve_solver_name(dynamics="hydrostatic",
                               discretization="speedy") == "speedy_primitive_equations"


def test_factory_builds_and_steps_held_suarez():
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    model = create_atmosphere_dycore(_cfg(), grid, sigma)
    assert isinstance(model, sp.SpeedyPrimitiveEquationModel)
    s = sp.speedy_rest_state(grid, sigma)
    s = s._replace(T_hat=s.T_hat.replace(
        data=s.T_hat.data.at[3, -1].add(0.5)))
    for _ in range(4):
        s = model.step(s, 2400.0, physics_fn=held_suarez_forcing_spectral)
    assert np.all(np.isfinite(np.asarray(s.vor_hat.data)))
    assert float(jnp.abs(s.vor_hat.data).max()) > 0


@pytest.mark.parametrize("dc,match", [
    (dict(fix_mass=True), "no mass fixer"),
    (dict(energy_fixer=True), "energy_fixer"),
    (dict(time_integrator="ssp_rk3"), "time_integrator"),
    (dict(hyperdiff_scale=2.0), "hyperdiff_scale"),
])
def test_factory_refusals(dc, match):
    grid = sp.create_speedy_grid(30)
    with pytest.raises(ValueError, match=match):
        create_atmosphere_dycore(_cfg(**dc), grid, sp.speedy_sigma_coordinate(8))


def test_factory_refuses_non_speedy_levels():
    from legoesm.grids.vertical import create_sigma_coordinate
    with pytest.raises(ValueError, match="midpoints"):
        create_atmosphere_dycore(_cfg(), sp.create_speedy_grid(30),
                                 create_sigma_coordinate(8))


def test_model_driver_refuses_clearly(tmp_path):
    from legoesm.driver.model_driver import ModelDriver
    with pytest.raises(NotImplementedError, match="speedy"):
        ModelDriver(_cfg(), output_dir=tmp_path)


def test_create_model_by_solver_name():
    from legoesm.atmosphere.dynamics import create_model
    m = create_model("speedy_primitive_equations", grid=sp.create_speedy_grid(30),
                     sigma_coord=sp.speedy_sigma_coordinate(8))
    assert isinstance(m, sp.SpeedyPrimitiveEquationModel)
