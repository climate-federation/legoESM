"""amip_sota at C48 on Levante: the deck's vertical coordinate covers C48
terrain, and its paths script supplies the start file the shared Levante
paths lack (user decisions 2026-10-15)."""
from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from legoesm.driver.run_config_yaml import load_yaml_config

_REPO = pathlib.Path(__file__).resolve().parents[2]
_AMIP = _REPO / "config" / "amip"


def _flags(launcher: pathlib.Path, pre: str = "") -> list[str]:
    out = subprocess.run(
        ["bash", "-c", f'{pre}source "{launcher}" >/dev/null 2>&1; '
                       'printf "%s\\0" "${AMIP_PATH_FLAGS[@]}"'],
        capture_output=True, check=True, env={"PATH": os.defpath})
    return [f for f in out.stdout.decode().split("\0") if f]


def _value(flags, name):
    return flags[flags.index(name) + 1]


def test_deck_uses_transition_exponent_2():
    from scripts.run import run_amip
    parser = run_amip.build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(_AMIP / "amip_sota.yaml"), parser))
    flags = _flags(_AMIP / "amip_sota.sh")
    cfg = run_amip.build_config_from_args(
        run_amip._postprocess_args(parser.parse_args(flags), parser))
    # This historical deck predates the column-loop requirement for multilayer land.
    with pytest.raises(
        ValueError,
        match=r"\AInvalid ExperimentConfig:\n  use_multilayer_land runs in production "
              r"only on the column loop.*\Z",
    ):
        cfg.validate_strict()
    assert cfg.grid.transition_exponent == 2


def test_sota_paths_pick_the_37_level_start_file_and_shared_terrain():
    sota, shared = _flags(_AMIP / "amip_sota.sh"), _flags(_AMIP / "amip_production.sh")
    assert _value(sota, "--ic-path") == "/scratch/b/b309178/era5_ic_1979-01-01.zarr"
    assert _value(shared, "--ic-path") != _value(sota, "--ic-path")
    assert "--clm-surfdata-path" in sota and "--land-mask-file" in sota
    assert (_value(sota, "--topography") == _value(shared, "--topography")
            and _value(sota, "--topography").endswith("etopo2022_60s_0p25deg.nc"))


def test_sota_start_file_survives_a_shell_that_sourced_the_shared_paths():
    pre = f'source "{_AMIP / "amip_production.sh"}" >/dev/null 2>&1; '
    assert (_value(_flags(_AMIP / "amip_sota.sh", pre), "--ic-path")
            == "/scratch/b/b309178/era5_ic_1979-01-01.zarr")
