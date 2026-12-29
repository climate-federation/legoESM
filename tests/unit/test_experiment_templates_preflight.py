"""Every experiment template must pass the driver's own setup check as built (#3248)."""

import pytest

from legoesm.driver.config import GridConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.forcing.experiments import EXPERIMENT_TEMPLATES, create_experiment_config


@pytest.mark.parametrize("name", sorted(EXPERIMENT_TEMPLATES))
def test_template_passes_setup_check(name, tmp_path):
    cfg = create_experiment_config(name)
    ModelDriver(cfg, output_dir=str(tmp_path)).preflight_build()


def test_default_lane_is_mpas_and_a_callers_grid_is_kept():
    cfg = create_experiment_config("piControl")
    assert (cfg.grid.grid_type, cfg.grid.resolution) == ("mpas", 4)
    assert cfg.dycore.discretization == "mpas"
    assert create_experiment_config("piControl", grid_type="latlon").grid.resolution == 16
    grid = GridConfig(grid_type="latlon", resolution=8)
    cfg = create_experiment_config("piControl", grid=grid, discretization="latlon_cgrid")
    assert cfg.grid == grid and cfg.dycore.discretization == "latlon_cgrid"
