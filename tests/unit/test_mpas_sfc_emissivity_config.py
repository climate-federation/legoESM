"""#2826: the MPAS column lane builds its radiation from the run's
``sfc_emissivity``, not the radiation module's own default (0.98), and the
production deck pins the value MPAS production always ran with."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
    from legoesm import constants
    assert d["sfc_emissivity"] == 0.98
    assert d["emissivity_ice"] == constants.emissivity_ice
    assert d["emissivity_land"] == constants.emissivity_land
    # The keys must also survive the run script's own loader and config builder.
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run import run_amip
    parser = run_amip.build_arg_parser()
    parser.set_defaults(**load_yaml_config(
        str(_REPO / "config" / "amip" / "amip_production.yaml"), parser))
    cfg = run_amip.build_config_from_args(parser.parse_args([]))
    assert (cfg.sfc_emissivity, cfg.emissivity_ice, cfg.emissivity_land) == (
        0.98, constants.emissivity_ice, constants.emissivity_land)


def test_mixed_elevated_cell_emits_land_at_its_full_lapse_anchor(
        tmp_path, monkeypatch):
    """The land tile of a part-land cell is cooled by the whole lapse
    correction; the sea tile by none of it."""
    from legoesm import constants
    from tests.unit import test_mpas_multilayer_land_port as lp
    lp._patch_land_loaders(monkeypatch)
    z, lapse = 2000.0, 6.5
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1.0, start_day=0.0, dataset="analytical", radiation="rrtmgp",
        convection="none", turbulence="none", microphysics="none",
        cloud_scheme="none", use_multilayer_land=False,
        land_mask_path="synthetic.nc", land_lapse_K_per_km=lapse,
        precision="fp64", distributed=False,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path / "lapse"))
    d.setup()
    n = d.state.T.data.shape[0]
    f, sst = jnp.full(n, 0.5), jnp.full(n, 290.0)
    d._f_land = f
    d.physics.albedo_land = jnp.full(n, 0.2)
    d.state = d.state._replace(phis=d.state.phis.replace(
        data=jnp.full(n, z * constants.g)))
    d.get_sst_sic = lambda day: (sst, jnp.zeros(n))
    forcing = d.export_mpas_step()["forcing"]
    emit = (forcing["sfc_emissivity"] * constants.sigma_sb
            * forcing["T_sfc_rad"] ** 4)
    expected = constants.sigma_sb * (
        0.5 * cfg.sfc_emissivity * sst ** 4
        + 0.5 * cfg.emissivity_land * (sst - lapse * z / 1000.0) ** 4)
    np.testing.assert_allclose(emit, expected, rtol=1e-12)


@pytest.mark.parametrize("scheme", ["rrtmgp", "ecrad_ifs"])
def test_column_tile_emission_and_inversion(tmp_path, scheme):
    """Real column driver -> radiation boundary consumer -> gross LW round trip.

    Synthetic water/ice/land cells use unequal emissivities and temperatures;
    scalar emission is a planted violation, not a perturbation of zero.
    """
    from legoesm import constants
    from legoesm.atmosphere.physics.radiation.integration import resolve_land_radiative_bc
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1.0, start_day=0.0, dataset="analytical", radiation="rrtmgp",
        convection="none", turbulence="none", microphysics="none",
        cloud_scheme="none", use_multilayer_land=False,
        sfc_emissivity=0.93, emissivity_ice=0.87, emissivity_land=0.81,
        precision="fp64", distributed=False,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path / "tiles"))
    d.setup()
    n = d.state.T.data.shape[0]
    f = jnp.resize(jnp.array([0., 0., 1., 0.3]), n)
    sic = jnp.resize(jnp.array([0., 1., 0., 0.6]), n)
    sst = jnp.full(n, 290.)
    d._f_land = f
    d.physics.albedo_land = jnp.full(n, 0.2)
    d.get_sst_sic = lambda day: (sst, sic)
    exp = d.export_mpas_step()
    forcing = exp["forcing"]
    rcfg = exp["phys_cfg"].radiation._replace(scheme=scheme)
    def boundary(forcing):
        return resolve_land_radiative_bc(forcing, rcfg, n, sst, None)
    T, eps = boundary(forcing)
    Tjit, ejit = jax.jit(boundary)(forcing)
    np.testing.assert_allclose(Tjit, T, atol=1e-12, rtol=1e-14)
    np.testing.assert_allclose(ejit, eps, atol=1e-14)
    sea_anchor = (1-sic)*sst + sic*cfg.T_ice
    # No terrain here: cold land starts at its prescribed sea anchor.
    expected_eps = (1-f)*((1-sic)*cfg.sfc_emissivity + sic*cfg.emissivity_ice) + f*cfg.emissivity_land
    expected_emit = constants.sigma_sb * (
        (1-f)*((1-sic)*cfg.sfc_emissivity*sst**4
               + sic*cfg.emissivity_ice*cfg.T_ice**4)
        + f*cfg.emissivity_land*sea_anchor**4)
    emit = eps*constants.sigma_sb*T**4
    np.testing.assert_allclose(eps, expected_eps, rtol=1e-14)
    np.testing.assert_allclose(emit, expected_emit, atol=2e-12, rtol=0)
    La = jnp.full(n, 310.)
    # Independent tile budget, inverted through the selector used by the
    # coupled driver. A mismatched scalar inversion must visibly fail.
    from legoesm.forcing.surface_utils import surface_emissivity_for_lw_inversion
    net = expected_eps*La - expected_emit  # positive into the surface
    inverse_eps = surface_emissivity_for_lw_inversion(
        scheme, dynamic_emissivity=eps, static_sfc_emissivity=cfg.sfc_emissivity)
    recovered = (net + emit)/inverse_eps
    wrong = (net + cfg.sfc_emissivity*constants.sigma_sb*T**4)/cfg.sfc_emissivity
    assert float(jnp.max(jnp.abs(wrong-La))) > 1.
    np.testing.assert_allclose(recovered, La, atol=1e-12, rtol=0)
    # The former scalar boundary must fail the same energy test.
    old_emit = cfg.sfc_emissivity*constants.sigma_sb*sea_anchor**4
    assert float(jnp.max(jnp.abs(old_emit-expected_emit))) > 1.
    assert float(jnp.max(jnp.abs(emit-expected_emit))) < 2e-12
    if scheme == "rrtmgp":
        import json
        import os
        result = os.environ.get("I2918_BUDGET_JSON")
        if result:
            import hashlib
            import sys
            source = Path(sys.modules[ModelDriver.__module__].__file__)
            Path(result).write_text(json.dumps({
                "provenance": {
                    "source": str(source),
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "dtype": str(T.dtype), "n_columns": n,
                    "scheme": "rrtmgp", "kind": "synthetic unit-test boundary",
                    "water_ice_land_emissivities": [cfg.sfc_emissivity,
                                                    cfg.emissivity_ice,
                                                    cfg.emissivity_land],
                    "sst_K": 290., "ice_K": cfg.T_ice,
                    "incident_longwave_W_m2": 310.,
                },
                "labels": ["water", "ice", "land", "mixed"],
                "expected": np.asarray(expected_emit[:4]).tolist(),
                "before": np.asarray(old_emit[:4]).tolist(),
                "after": np.asarray(emit[:4]).tolist(),
                "closure_max_W_m2": float(jnp.max(jnp.abs(emit-expected_emit))),
                "roundtrip_max_W_m2": float(jnp.max(jnp.abs(recovered-La))),
            }, indent=2))

            import runpy
            from unittest.mock import patch
            plot = _REPO / "scripts/plot/plot_surface_emissivity_i2918.py"
            output = str(Path(result).with_suffix(".png"))
            with patch.object(sys, "argv", [str(plot), result, output]):
                runpy.run_path(str(plot), run_name="__main__")
            assert Path(output).stat().st_size > 0
