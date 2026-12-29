"""Every experiment template must pass the driver's own setup check as built (#3248)."""

import pytest

from legoesm.driver.config import DycoreConfig, GridConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.forcing.experiments import EXPERIMENT_TEMPLATES, create_experiment_config


@pytest.mark.parametrize("name", sorted(EXPERIMENT_TEMPLATES))
def test_template_passes_setup_check(name, tmp_path):
    cfg = create_experiment_config(name)
    assert cfg.ic == "standard"
    ModelDriver(cfg, output_dir=str(tmp_path)).preflight_build()


def test_default_lane_is_mpas_and_a_callers_grid_is_kept():
    cfg = create_experiment_config("piControl")
    assert (cfg.grid.grid_type, cfg.grid.resolution) == ("mpas", 4)
    assert cfg.dycore.discretization == "mpas"
    assert create_experiment_config("piControl", grid_type="latlon").grid.resolution == 16
    grid = GridConfig(grid_type="latlon", resolution=8)
    cfg = create_experiment_config("piControl", grid=grid, discretization="latlon_cgrid")
    assert cfg.grid == grid and cfg.dycore.discretization == "latlon_cgrid"


@pytest.mark.parametrize("cube", [
    {"column_lane": True},
    {"discretization": "fv3_duo"},
    {"dycore": DycoreConfig(column_lane=True)},
])
def test_naming_the_cube_core_keeps_the_cube_grid(cube):
    cfg = create_experiment_config("piControl", resolution=8, **cube)
    assert (cfg.grid.grid_type, cfg.grid.resolution) == ("cubed_sphere", 8)
    assert cfg.dycore.discretization == "fv3_duo"


def test_cube_column_lane_override_still_passes_setup_check(tmp_path):
    cfg = create_experiment_config(
        "piControl", column_lane=True, precision="fp64", nlev=5, resolution=8)
    ModelDriver(cfg, output_dir=str(tmp_path)).preflight_build()


def test_bare_cube_resolution_is_refused_not_read_as_an_mpas_level():
    with pytest.raises(ValueError, match=r'42,949,672,962 cells.*cubed_sphere'):
        create_experiment_config("piControl", resolution=16)
    assert create_experiment_config("piControl", resolution=6).grid.resolution == 6


def test_standard_start_keeps_a_callers_ic_and_other_grids():
    assert create_experiment_config("piControl", ic="default").ic == "default"
    for grid_type in ("latlon", "gaussian", "cubed_sphere"):
        assert create_experiment_config("piControl", grid_type=grid_type).ic == "default"
