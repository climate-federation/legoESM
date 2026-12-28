"""``microphysics: thompson`` runs on every global lane the user guide names.

The scheme reads the vertical velocity.  Hybrid levels take it from the dycore's own
pressure velocity; before, plain ``thompson`` stopped there at the first step.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import integration as MI
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver

LANES = {
    "mpas": (dict(grid_type="mpas", resolution=3), dict(discretization="mpas")),
    "cube": (dict(grid_type="cubed_sphere", resolution=8), dict(discretization="fv3_duo", column_lane=True)),
}


@pytest.mark.parametrize("lane, coord", [("mpas", "hybrid"), ("mpas", "sigma"), ("cube", "hybrid")])
def test_thompson_runs_and_reads_the_vertical_velocity(lane, coord, tmp_path, monkeypatch):
    seen = []
    build = MI._hydrostatic_w_for_thompson

    def spy(*args, **kw):
        w = build(*args, **kw)
        jax.debug.callback(lambda x: seen.append(np.asarray(x)), w)
        return w

    monkeypatch.setattr(MI, "_hydrostatic_w_for_thompson", spy)
    grid, dycore = LANES[lane]
    if coord == "sigma":
        dycore = {**dycore, "vertical_form": "sb81_theta"}
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(**grid, nlev=10, vertical_coord=coord),
        dycore=DycoreConfig(model_type="hydrostatic", dt=300.0, **dycore),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1201.0 / 86400.0, dataset="analytical", distributed=False, n_devices=1,
        turbulence="none", radiation="gray", convection="none", microphysics="thompson",
        gravity_wave_drag="none", cloud_scheme="none", precision="fp64"), output_dir=str(tmp_path))
    driver.setup()
    assert driver.run() == "COMPLETED"
    jax.effects_barrier()
    assert seen and all(np.isfinite(w).all() for w in seen)
    assert 0.0 < np.abs(seen[-1]).max() < 5.0
    assert bool(jnp.all(jnp.isfinite(driver.state.T.data)))
