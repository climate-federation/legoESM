"""#2826: the MPAS column lane builds its radiation from the run's
``sfc_emissivity``, not the radiation module's own default (0.98), and the
production deck pins the value MPAS production always ran with."""
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig  # noqa: E402
from legoesm.driver.config import (  # noqa: E402
    DycoreConfig,
    ExperimentConfig,
    GridConfig,
    OutputConfig,
)
from legoesm.driver.model_driver import ModelDriver  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_EPS = 0.93   # neither the radiation default (0.98) nor the config default


def test_mpas_column_lane_radiation_uses_config_sfc_emissivity(tmp_path):
    assert _EPS not in (RRTMGPConfig().sfc_emissivity,
                        ExperimentConfig().sfc_emissivity)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1.0, start_day=0.0, dataset="analytical", radiation="rrtmgp",
        convection="none", turbulence="none", microphysics="none",
        sfc_emissivity=_EPS, precision="fp64", distributed=False,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path / "run"))
    d.setup()
    exp = d.export_mpas_step()   # the closures _run_column builds, no step
    assert exp["phys_cfg"].radiation.rrtmgp.sfc_emissivity == _EPS
    # Both ends of the coupling: the coupled driver inverts radiation's
    # surface net LW with the pipeline's open-water emissivity; it must be
    # the value radiation emitted with.
    assert d.physics.emissivity_ocean == _EPS


def test_production_deck_pins_mpas_emissivity():
    from legoesm.driver.run_config_yaml import read_yaml_with_includes
    d = read_yaml_with_includes(_REPO / "config" / "amip" /
                                "amip_production.yaml")
    assert d["sfc_emissivity"] == 0.98
