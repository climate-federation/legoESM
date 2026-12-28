"""``microphysics: thompson`` runs on every global lane the user guide names.

The scheme reads the vertical velocity.  Hybrid levels take it from the dycore's own
pressure velocity; before, plain ``thompson`` stopped there at the first step.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import thompson as TA
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver

LANES = {
    "mpas": (dict(grid_type="mpas", resolution=3), dict(discretization="mpas")),
    "latlon": (dict(grid_type="latlon", resolution=8), dict(discretization="latlon_cgrid")),
    "latlon_2_devices": (dict(grid_type="latlon", resolution=8), dict(discretization="latlon_cgrid")),
    "latlon_column": (dict(grid_type="latlon", resolution=8), dict(discretization="latlon_cgrid", column_lane=True)),
    "gaussian": (dict(grid_type="gaussian", resolution=8), dict(discretization="spectral", energy_fixer=False)),
    "gaussian_column": (dict(grid_type="gaussian", resolution=8), dict(discretization="spectral", column_lane=True)),
    "cube": (dict(grid_type="cubed_sphere", resolution=8), dict(discretization="fv3_duo", column_lane=True)),
}


@pytest.mark.parametrize("lane, coord", [
    ("mpas", "hybrid"), ("mpas", "sigma"), ("cube", "hybrid"), ("latlon", "hybrid"), ("latlon", "sigma"),
    ("latlon_column", "hybrid"), ("latlon_column", "sigma"),
    ("gaussian", "sigma"), ("gaussian", "hybrid"), ("gaussian_column", "sigma"), ("gaussian_column", "hybrid"),
    pytest.param("latlon_2_devices", "hybrid", marks=pytest.mark.skipif(
        jax.device_count() < 2, reason="needs XLA_FLAGS=--xla_force_host_platform_device_count=2"))])
def test_thompson_runs_and_reads_the_vertical_velocity(lane, coord, tmp_path, monkeypatch):
    seen = []
    step = TA.thompson_wrf_step

    def spy(*args, **kw):
        jax.debug.callback(lambda x: seen.append(np.asarray(x)), args[3])
        return step(*args, **kw)

    monkeypatch.setattr(TA, "thompson_wrf_step", spy)
    grid, dycore = LANES[lane]
    if coord == "sigma" and lane == "mpas":
        dycore = {**dycore, "vertical_form": "sb81_theta"}
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(**grid, nlev=10, vertical_coord=coord),
        dycore=DycoreConfig(model_type="hydrostatic", dt=300.0, **dycore),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1201.0 / 86400.0, dataset="analytical", distributed=False,
        n_devices=2 if "2_devices" in lane else 1, enable_latlon_spmd="2_devices" in lane,
        turbulence="none", radiation="gray", convection="none", microphysics="thompson",
        gravity_wave_drag="none", cloud_scheme="none", precision="fp64"), output_dir=str(tmp_path))
    driver.setup()
    assert driver.run() == "COMPLETED"
    jax.effects_barrier()
    assert seen and all(np.isfinite(w).all() for w in seen)
    assert 0.0 < np.abs(seen[-1]).max() < 5.0
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(driver.state))
