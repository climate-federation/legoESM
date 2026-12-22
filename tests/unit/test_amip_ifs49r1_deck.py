"""config/amip/amip_ifs49r1.yaml: the production deck with OpenIFS 49r1 CLOUDSC,
the faithful CUMASTRN convection (votes VC2a, VC22-VC32) and ecRad 49r1
radiation (votes L1-L28).

Pins that the deck resolves to the IFS lane and adds no validate_strict error
to production's, and that its RESOLVED config differs from
production only in the rows the votes name; and that run_amip refuses
``--clouds resolved`` with any other microphysics (VC31b).
"""
from __future__ import annotations

import pathlib

import pytest

from legoesm.driver.run_config_yaml import load_yaml_config

_AMIP = pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"
_PROD = _AMIP / "amip_production.yaml"
_IFS = _AMIP / "amip_ifs49r1.yaml"

# Resolved-config rows the IFS deck changes relative to production (VC25):
# the scheme selection, the IFS order, and the production rows that error or
# conflict under ifs_cloudsc.
_EXPECTED_DIFF = {
    "microphysics", "convection", "bechtold_use_ifs_ascent", "cld_macmic_num_steps",
    "morrison_ice_snow_d_auto", "morrison_warm_rain_scheme",
    "morrison_warm_rain_incloud",
    "homogeneous_ice_nucleation", "nc_from_aerosol", "use_clubb_cloud_fraction",
    "cloud_scheme", "clubb_liquid_partition",
    "cloud_cam6_rhmini", "cloud_cam6_rhmaxi", "cloud_cam6_rhminis",
    "cloud_cam6_rhmaxis",
    "zm_c0_lnd", "zm_c0_ocn", "zm_ke", "zm_dmpdz", "zm_tau", "zm_capelmt",
    "zm_detrain_phase_width_K", "zm_detrain_number_width_kgkg_s",
    "zm_trigger_width_J_kg",
    # ecRad 49r1 radiation (votes L1, L18, L20, C2/C3): the scheme, the lane
    # aerosol row it never reads, the RRTMGP-only overhead layer that errors
    # under it, and ecRad's own CAMS aerosol climatology
    "radiation", "aerosol_forcing", "rrtmgp_overhead_layer",
    "ecrad_ifs_aerosol_file",
    # RRTMGP gas-table set: production selects "full"; ecRad reads neither
    # set and validate_strict refuses "full" under it (2026-11-12)
    "rrtmgp_gas_tables",
    # WMS non-orographic drag + METHOX (wms_ozone votes G1, M1-M2)
    "gravity_wave_drag", "ifs_methox", "ifs_ozone_chem",
}


def _args(deck, argv=()):
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    p.set_defaults(**load_yaml_config(str(deck), p))
    return p, p.parse_args(list(argv))


def _cfg(deck):
    from scripts.run import run_amip
    return run_amip.build_config_from_args(_args(deck)[1])


def _flat(x, prefix=""):
    if hasattr(x, "_asdict"):
        out = {}
        for k, v in x._asdict().items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix.rstrip("."): x}


def _strict_errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return set(str(e).splitlines()[1:])
    return set()


def test_deck_resolves_to_the_ifs_lane_and_validates():
    cfg = _cfg(_IFS)
    assert cfg.microphysics == "ifs_cloudsc"
    assert cfg.convection == "bechtold" and cfg.bechtold_use_ifs_ascent is True
    assert cfg.cld_macmic_num_steps == 1
    assert cfg.cloud_scheme == "resolved"
    assert cfg.dycore.discretization == "mpas"
    assert cfg.radiation == "ecrad_ifs" and cfg.aerosol_forcing == "off"
    assert cfg.ecrad_ifs_aerosol_file.endswith("aerosol_cams_climatology_43R3a.nc")
    # the launcher supplies the land/IC files both decks need; with them
    # absent, the IFS deck raises no error production does not raise
    # (lane aerosols off: it may raise fewer)
    assert _strict_errors(cfg) <= _strict_errors(_cfg(_PROD))


def test_run_amip_accepts_resolved_clouds_with_cloudsc():
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    a = p.parse_args(["--dataset", "analytical", "--clouds", "resolved",
                      "--microphysics", "ifs_cloudsc", "--convection", "bechtold",
                      "--bechtold-use-ifs-ascent"])
    run_amip._postprocess_args(a, p, [])


def test_resolved_config_differs_from_production_only_in_voted_rows():
    prod, ifs = _flat(_cfg(_PROD)), _flat(_cfg(_IFS))
    assert prod.keys() == ifs.keys()
    diff = {k for k in prod if prod[k] != ifs[k]}
    assert diff == _EXPECTED_DIFF


@pytest.mark.parametrize("micro", ["morrison", "sundqvist", "kessler"])
def test_run_amip_refuses_resolved_clouds_without_cloudsc(micro):
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    a = p.parse_args(["--dataset", "analytical", "--clouds", "resolved",
                      "--microphysics", micro])
    with pytest.raises(SystemExit):
        run_amip._postprocess_args(a, p, [])


def test_deck_selects_wms_drag_and_methox():
    """Votes G1a/M2a: composite CAM6 orographic + 49r1 WMS, METHOX on."""
    cfg = _cfg(_IFS)
    assert cfg.gravity_wave_drag == "mcfarlane+ifs_wms"
    assert cfg.ifs_methox is True
    assert cfg.ifs_ozone_chem is True


def test_enthcons_deck_differs_from_the_ifs_deck_in_one_row():
    """config/amip/amip_ifs49r1_enthcons.yaml (#2571): the IFS deck with
    OpenIFS's own LMFENTHCONS form instead of the exact-closing default;
    nothing else in the resolved config moves, and the row reaches the scheme."""
    from legoesm.driver.physics_pipeline import _resolve_convection

    base, enth = _cfg(_IFS), _cfg(_AMIP / "amip_ifs49r1_enthcons.yaml")
    a, b = _flat(base), _flat(enth)
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {
        "bechtold_ifs_enthalpy_correction"}
    assert base.bechtold_ifs_enthalpy_correction == "exact"
    assert _resolve_convection(base)[1].ifs_enthalpy_correction == "exact"
    assert _resolve_convection(enth)[1].ifs_enthalpy_correction == "openifs"


def test_icon_wms_deck_differs_from_production_in_the_drag_row_only():
    """config/amip/amip_production_icon_wms.yaml (ICON GWD votes G3): production
    with ICON's WMS settings next to the orographic member; the row reaches the
    lane factory as the ICON preset."""
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.ifs_wms import icon_wms_config
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import get_gwd_fn

    prod, icon = _cfg(_PROD), _cfg(_AMIP / "amip_production_icon_wms.yaml")
    a, b = _flat(prod), _flat(icon)
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"gravity_wave_drag"}
    assert icon.gravity_wave_drag == "mcfarlane+icon_wms"
    assert _strict_errors(icon) <= _strict_errors(prod)
    name, _, sub = get_gwd_fn(GravityWaveDragConfig(scheme="icon_wms"))
    assert name == "icon_wms" and sub == icon_wms_config()


def test_icon_cariolle_deck_differs_from_ifs_in_one_row():
    from legoesm.atmosphere.physics.radiation.ozone_cariolle import OzoneCariolleConfig
    from legoesm.driver.config import ExperimentConfig

    icon_path = _AMIP / "amip_ifs49r1_icon_cariolle.yaml"
    ifs_parser, _ = _args(_IFS)
    icon_parser, _ = _args(icon_path)
    ifs_yaml = load_yaml_config(str(_IFS), ifs_parser)
    icon_yaml = load_yaml_config(str(icon_path), icon_parser)
    assert icon_yaml == dict(ifs_yaml, ozone_chem_variant="icon")
    ifs, icon = _cfg(_IFS), _cfg(icon_path)
    assert ifs.ozone_chem_variant == ExperimentConfig().ozone_chem_variant == "ifs"
    assert OzoneCariolleConfig().variant == "ifs"
    assert icon.ozone_chem_variant == "icon" and icon.ifs_ozone_chem
    assert _flat(icon) == dict(_flat(ifs), ozone_chem_variant="icon")
    assert _strict_errors(ifs) == _strict_errors(icon)
