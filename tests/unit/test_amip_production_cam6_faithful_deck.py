"""The CAM-faithful AMIP deck: resolves, adds no validation error to its control, and
selects the CAM6 choices it names; production selects none of them."""
import pathlib

import pytest

from legoesm.driver.config import ExperimentConfig
from legoesm.driver.run_config_yaml import load_yaml_config
from tests.unit.test_amip_production_prognostic_nc_deck import _cfg

_AMIP = pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"
_CAM6 = {
    "physics_height_form": "cam_fv", "cam_saturation_curves": "goff_gratch",
    "zm_parcel_heat_capacities": "cam6", "clubb_mixing_length_thvm": "clubb",
    "clubb_host_thetal_form": "cam21", "clubb_friction_heating": "column", "clubb_surface_stress": "implicit", "clubb_rcm_supersat": "cam21", "clubb_levels": "cesm", "clubb_hydrometeor_mixing": "cam6", "morrison_mg2_snow_accretes_rain": True, "morrison_mg2_cam_inputs": True, "cam6_ozone_above_top": True, "orbit_year": 1979, "rrtmgp_gas_tables": "rrtmg_sw",
    "morrison_melt_sharpness": 40.0, "rrtmgp_ice_optics": "cam6_mitchell",
    "rrtmgp_liquid_optics": "cam6_gammadist", "sfc_emissivity": 1.0,
    "cloud_rad_incloud_cf_floor": 1.0e-4, "rad_held_heating_mass_rescale": True,
    "rrtmgp_ghg_profile": "cam_trcmix", "gravity_wave_drag": "cam6_ridge",
    "morrison_prognostic_droplet_number": True, "cloud_cam6_rad_prognostic_nc": True,
    "morrison_cirrus_nucleation": "cam6_liu_penner", "morrison_cirrus_number_cap": "mg2_nimax",
    "cloud_cam6_carried_cover": True, "surface_coupler_air": True,
    "morrison_cirrus_mixed_phase_standin": "cam6_hetfrz", "morrison_ice_nuc_radius": 1.0e-6,
    "cam_dry_adjustment": True, "cam_dew_limiter": True, "topo_smoothing": 0, "topo_zero_over_sea": False,
    "land_canopy_snow_masking": True, "land_canopy_snow": True,
    "land_canopy_two_stream_albedo": True, "surface_albedo_by_band": True,
    "land_soil_heat_scheme": "clm5", "land_soil_water_scheme": "clm5",
    "land_plant_water_stress": "hydraulics", "land_soil_column": "clm5",
    "land_ground_exchange": "clm5", "land_rain_snow_split": "clm5",
    "land_snow_ground_heat": "own",
    "land_canopy_plant_types": 5, "land_canopy_plant_constants": "clm5",
    "land_canopy_sw_scheme": "clm5", "land_snow_albedo_scheme": "snicar",
    "land_canopy_compact_initial_passes": 5, "land_canopy_compact_batch_size": 1024,
    "land_canopy_retry_steps": 40,
    "land_constant_latent_heat": True,
    "land_surface_water_scheme": "clm5",
    "land_canopy_interception": True, "cam6_activation_cloudborne": "droplets",
    "sst_var": "SST_cpl", "sic_var": "ice_cov", "sic_scale": 1.0,
}

_PATHS = [w for f in ("ic-path", "forcing-path", "sic-path", "solar-file", "ozone-file", "ghg-file",
                      "aerosol-file", "volcanic-aerosol-file", "topography", "output")
          for w in (f"--{f}", f"/dummy/{f}")] + ["--days", "10"]


def _launched(deck):
    """The deck resolved as run_amip resolves it, with dummy launch paths."""
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    p = build_arg_parser()
    p.set_defaults(**load_yaml_config(str(deck), p))
    return build_config_from_args(_postprocess_args(p.parse_args(_PATHS), p))


def _errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return str(e).splitlines()
    return []


def test_faithful_deck_selects_cam6_and_production_does_not():
    prod, f = (_cfg(_AMIP / f"amip_production{s}.yaml") for s in ("", "_cam6_faithful"))
    assert {k: getattr(f, k) for k in _CAM6} == _CAM6
    assert not [k for k, v in _CAM6.items() if getattr(prod, k) == v]
    # CLM5's five snow layers are production's too
    assert {(c.land_snow_scheme, c.land_snow_layers) for c in (prod, f)} == {("layered", "clm5")}
    assert f.morrison_droplet_activation == "cam6_modal"
    assert f.tofd_beljaars and not f.morrison_do_graupel
    assert (prod.tofd_beljaars, prod.morrison_do_graupel) == (False, True)
    assert [c.dycore.mpas_wind_vertical_scheme for c in (prod, f)] == ["form", "ppm"]
    assert [(c.dycore.mpas_vert_advection_scheme, c.dycore.tracer_vertical_scheme, c.dycore.mpas_nu_vert4_T)
            for c in (prod, f)] == [("sb", "van_leer", 2.0e-6), ("ppm", "ppm", 2.0e-7)]
    assert [(c.dycore.mpas_tracer_horizontal_scheme, c.dycore.mpas_theta_horizontal_scheme)
            for c in (prod, f)] == [("advective", "form"), ("flux_fct3", "mpas3")]
    assert f.dycore.mpas_tracer_coef_3rd_order == 1.0
    for k in ("cam6_h2o_ch4ox_file", "hetfrz_aerosol_file", "oro_ridge_path",
              "cam6_radiation_aerosol_optics_file", "cirrus_aerosol_file", "cam6_activation_aerosol_file",
              "sea_ice_snow_init_file"):
        assert getattr(f, k) and not getattr(prod, k), k


@pytest.mark.parametrize("deck", ["_cam6_control", "_cam6_faithful"])
def test_cam6_decks_add_no_validation_error_to_production(deck):
    known = _errors(_launched(_AMIP / "amip_production.yaml"))
    cfg = _launched(_AMIP / f"amip_production{deck}.yaml")
    tofd = _launched(_AMIP / "amip_tofd_beljaars.yaml")     # the deck that introduced the file
    assert pathlib.Path(cfg.tofd_sgh30_path).name == pathlib.Path(tofd.tofd_sgh30_path).name != ""
    assert cfg.tofd_sgh30_sha256 == tofd.tofd_sgh30_sha256
    if not pathlib.Path(cfg.tofd_sgh30_path).is_file():     # the deck's file exists on its cluster only
        known += ["Invalid ExperimentConfig:", "  tofd_beljaars requires an existing tofd_sgh30_path"]
    new = [e for e in _errors(cfg) if e not in known]
    assert not new, new


@pytest.mark.parametrize("row", [
    {"cam_dry_adjustment": True}, {"cam_dew_limiter": True}, {"cam6_h2o_ch4ox_file": "/dummy.nc"}])
def test_column_lane_options_are_refused_elsewhere(row):
    cfg = ExperimentConfig()
    assert not cfg.column_loop_lane
    (name, _), = row.items()
    want = f"{name} runs only on the MPAS column lane"
    assert not any(want in e for e in _errors(cfg))
    assert any(want in e for e in _errors(cfg._replace(**row)))
