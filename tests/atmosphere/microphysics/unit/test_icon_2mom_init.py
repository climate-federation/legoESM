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


def test_namelist_names_ignore_case(tmp_path, monkeypatch):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup

    seen = []

    def capture(inwp_gscp, cfg, cloud_type, ccn):
        seen.append((cfg, cloud_type, ccn))
        raise InterruptedError

    monkeypatch.setattr(setup, "init_2mom_scheme_once", capture)
    names = {"ccn_Ncn0": 5.0e8, "D_conv_ii": 8.0e-5, "luse_mu_Dm_rain": True}
    for cfg in (names, {k.lower(): v for k, v in names.items()}):
        with pytest.raises(InterruptedError):
            setup.two_moment_mcrph_init(4, table_directory=tmp_path, cfg_2mom=cfg)
    assert seen[0] == seen[1]
    assert seen[0][0]["d_conv_ii"] == 8.0e-5 and seen[0][2]["ncn0"] == 5.0e8


def test_ascii_table_accepts_fortran_exponents(tmp_path, monkeypatch):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_dmin_wetgrowth as dmin

    monkeypatch.setattr(dmin, "resample_dmin_wetgrowth", lambda *arrays: arrays)
    path = tmp_path / "dmin.dat"
    path.write_text("1 2 1 1\n5.0+4\n-1.5+1 2.0D0\n1.0-03\n2*2.5E-3\n7.-4\n-3.25-2\n")
    x1, x2, x3, x4, table = dmin._read_dmin_ascii(path)
    assert x1.tolist() == [5.0e4] and x2.tolist() == [-15.0, 2.0]
    assert x3.tolist() == [1.0e-3] and x4.tolist() == [2.5e-3]
    assert table.ravel(order="F").tolist() == [7.0e-4, -3.25e-2]


def test_unknown_namelist_name_raises(tmp_path):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup

    with pytest.raises(ValueError, match="nu_ice"):
        setup.two_moment_mcrph_init(4, table_directory=tmp_path, cfg_2mom={"nu_ice": 0.5})
