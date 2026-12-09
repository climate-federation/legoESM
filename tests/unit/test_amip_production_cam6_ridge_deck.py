"""config/amip/amip_production_cam6_ridge.yaml: the production deck with
CAM6's ridge orographic drag in place of McFarlane (one-change parity arm)."""
from __future__ import annotations

import pathlib

from legoesm.atmosphere.physics.gravity_wave_drag.config import CAM6RidgeConfig
from legoesm.driver.config import CAM6_RIDGE_DECK_FIELDS
from legoesm.driver.physics_pipeline import gwd_config_for
from legoesm.driver.run_config_yaml import load_yaml_config, read_yaml_with_includes

_AMIP = pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"
_PROD = _AMIP / "amip_production.yaml"
_ARM = _AMIP / "amip_production_cam6_ridge.yaml"


def _cfg(deck):
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    p.set_defaults(**load_yaml_config(deck, p))
    return run_amip.build_config_from_args(p.parse_args([]))


def _strict_errors(cfg):
    # The decks alone lack the launcher's forcing paths, so validate_strict
    # reports those (as test_amip_ifs49r1_deck): compare the error sets.
    try:
        cfg.validate_strict()
    except ValueError as e:
        return set(str(e).splitlines()[1:])
    return set()


def _flat(x, prefix=""):
    if hasattr(x, "_asdict"):
        out = {}
        for k, v in x._asdict().items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix.rstrip("."): x}


def test_arm_differs_from_production_only_in_the_drag_scheme_and_its_table():
    prod, arm = _flat(_cfg(_PROD)), _flat(_cfg(_ARM))
    assert prod.keys() == arm.keys()
    assert {k for k in prod if prod[k] != arm[k]} == {"gravity_wave_drag", "oro_ridge_path"}
    assert prod["gravity_wave_drag"] == "mcfarlane" and prod["oro_ridge_path"] == ""
    assert arm["gravity_wave_drag"] == "cam6_ridge"


def test_arm_names_every_cam6_namelist_row_at_the_cam6_value():
    rows = read_yaml_with_includes(_ARM)
    ref = CAM6RidgeConfig()
    for f in CAM6_RIDGE_DECK_FIELDS:
        assert rows[f"cam6_ridge_{f}"] == getattr(ref, f), f
    assert gwd_config_for(_cfg(_ARM)).cam6_ridge == ref
    # the arm adds no strict-validation error to production's
    assert _strict_errors(_cfg(_ARM)) == _strict_errors(_cfg(_PROD))
