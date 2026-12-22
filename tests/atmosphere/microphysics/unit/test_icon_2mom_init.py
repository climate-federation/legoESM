"""Host initializer coverage against the compiled ICON bank."""

import gzip
import json
from pathlib import Path

import jax
import numpy as np
import pytest

PV = Path(__file__).resolve().parents[4] / ".physics-validator/icon_oracle/sb2m"


@pytest.fixture(scope="module")
def digests():
    with gzip.open(PV / "banked/init_digests.json.gz", "rt") as bank:
        return json.load(bank)


@pytest.mark.parametrize("case", (
    "g4_default", "g5_profiles", "g5_ccn_override", "g7_vivek", "g7_overrides", "g4_polluted",
    "g4_intermediate", "g4_continental",
))
def test_initializer_bitwise(case, tmp_path, monkeypatch, digests):
    monkeypatch.syspath_prepend(str(PV))
    from run_init import _port_snapshot, snapshot_digests
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as kernel

    assert jax.config.x64_enabled
    expected = digests[case]
    snapshot = _port_snapshot(tmp_path, case)
    actual = snapshot_digests(snapshot)
    assert actual.keys() == expected.keys()
    mismatches = []
    for group, fields in expected.items():
        assert actual[group].keys() == fields.keys(), group
        mismatches.extend(f"{group}.{k}" for k in fields if actual[group][k] != fields[k])
    assert not mismatches, mismatches

    default_lut, default_axes, _ = kernel._SK_TABLE
    for key, default in zip(("ltable", "x1", "x2", "x3", "x4"), (default_lut, *default_axes), strict=True):
        assert not np.shares_memory(snapshot["sk"][key], default), key


def test_unknown_scheme_raises(tmp_path):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup

    with pytest.raises(ValueError, match="Unknown scheme inwp_gscp=6"):
        setup.two_moment_mcrph_init(6, table_directory=tmp_path)


def test_unknown_namelist_name_raises(tmp_path):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup

    with pytest.raises(ValueError, match="nu_ice"):
        setup.two_moment_mcrph_init(4, table_directory=tmp_path, cfg_2mom={"nu_ice": 0.5})
