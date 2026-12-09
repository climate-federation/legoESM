"""The CAM-faithful deck's aerosol / cloud-number block: resolves, validates, and
differs from the control in the rows it names."""
import pathlib

from tests.unit.test_amip_production_prognostic_nc_deck import _cfg

_AMIP = pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"


def test_faithful_deck_selects_cam_aerosol_droplet_number_and_cirrus():
    ctl = _cfg(_AMIP / "amip_production_cam6_control.yaml")
    f = _cfg(_AMIP / "amip_production_cam6_faithful.yaml")
    # the deck alone lacks the launch-time paths (topography, initial state); none of
    # its remaining complaints may concern this block
    try:
        f.validate_strict()
    except ValueError as e:
        assert not any(k in str(e) for k in ("cam6_radiation_aerosol", "cirrus", "droplet", "aerosol_ccn")), e
    assert ctl.cam6_radiation_aerosol_bulk_file is None and ctl.cam6_radiation_aerosol_strat_file is None
    assert f.cam6_radiation_aerosol_bulk_file.endswith("aero_1.9x2.5_L26_2000clim_c091112.nc")
    assert f.cam6_radiation_aerosol_strat_file.endswith("CMIP6ensAvg_c180923.nc")
    assert (f.cam6_radiation_aerosol_delta_scale, f.cam6_radiation_aerosol_strat_cyclic,
            f.cam6_radiation_aerosol_strat_cut_width_pa) == (True, False, 1000.0)
    assert f.morrison_prognostic_droplet_number is True and f.nc_from_aerosol is False
    assert f.morrison_specified_nc_droplet_sedimentation is False
    assert (f.morrison_droplet_activation, ctl.morrison_droplet_activation) == ("cam6_bulk", "cam6_modal")
    assert f.cloud_cam6_rad_prognostic_nc is True and ctl.cloud_cam6_rad_prognostic_nc is False
    assert (f.morrison_bulk_activation_qc_log_width, f.morrison_bulk_activation_cf_log_width) == (0.01, 0.01)
    assert f.morrison_cirrus_nucleation == "cam6_liu_penner" and ctl.morrison_cirrus_nucleation != "cam6_liu_penner"
    assert f.cirrus_aerosol_file.endswith("mam3_2000clim_mpas6.npz")
    assert (f.morrison_cirrus_mixed_phase_standin, ctl.morrison_cirrus_mixed_phase_standin) == ("cam6_bulk", "cooper")
    assert f.homogeneous_ice_nucleation is True and f.morrison_warm_rain_incloud is True
