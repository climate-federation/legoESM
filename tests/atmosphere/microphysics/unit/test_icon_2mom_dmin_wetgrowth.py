"""Host-float64 ICON dmin checks. Fixtures come from the standalone oracle."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import _icon_2mom_dmin_wetgrowth as dmin
from legoesm.atmosphere.physics.microphysics._icon_2mom_tables import DMIN_WG_GRAUPEL, PARTICLES

_ROOT = Path(__file__).resolve().parents[4]
_HARNESS = _ROOT / ".physics-validator/icon_oracle/sb2m/rem_b"
_BANK = _HARNESS / "banked/dmin"
_HAIL_DIGEST = "dmin_hail_resampled_digest.json"
_SPECIES = ("hail", "graupel")
_GEOMETRY = ("a_geo", "b_geo", "a_vel", "b_vel")
_HELPERS = ("dwg_fpi", "vent_v", "e_colli", "e_collw", "vfall_graupel", "Cice", "Cwater",
            "diff_vap_air", "dyn_visc_air", "esat_i", "esat_w", "esat_w_bolton", "Lh_m",
            "Lh_s", "Lh_e", "conduct_air", "conduct_water", "linint")


def _assert_bits(result, expected, label):
    actual, oracle = np.asarray(result), np.asarray(expected)
    assert actual.dtype == oracle.dtype
    assert actual.dtype in (np.float64, np.int64)
    assert actual.shape == oracle.shape
    np.testing.assert_array_equal(actual.view(np.uint64), oracle.view(np.uint64), err_msg=label)


def _assert_table(table, ref):
    for key, result in table.items():
        _assert_bits(result, ref[key], key)


@pytest.fixture(scope="module")
def dmin_runner():
    spec = importlib.util.spec_from_file_location("sb2m_rem_b_run_dmin", _HARNESS / "run_dmin.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_release_resampling_unchanged():
    release_oracle = _HARNESS.parent / "banked/fixtures/s2_dmin.npz"
    with np.load(release_oracle, allow_pickle=False) as ref:
        assert set(DMIN_WG_GRAUPEL) == set(ref.files)
        _assert_table(DMIN_WG_GRAUPEL, ref)


@pytest.mark.parametrize("species", _SPECIES)
def test_generated_lookup_bitwise(species):
    table = dmin.dmin_wetgrowth_lookupcreate(species)
    with np.load(_BANK / f"dmin_{species}.npz", allow_pickle=False) as ref:
        assert set(table) == set(ref.files) - {"in_geometry", "counts", "miss_mask"}
        _assert_table(table, ref)
        _assert_bits([PARTICLES[species][key] for key in _GEOMETRY], ref["in_geometry"], "particle geometry")


def test_resampled_banked_hail_digest(dmin_runner, tmp_path):
    with np.load(_BANK / "dmin_hail.npz", allow_pickle=False) as raw:
        resampled = dmin.resample_generated_dmin(raw)
    digests = dmin_runner.resampled_digests(resampled)
    oracle_dir = tmp_path / "oracle"
    port_dir = tmp_path / "port"
    oracle_dir.mkdir()
    port_dir.mkdir()
    shutil.copyfile(_BANK / _HAIL_DIGEST, oracle_dir / _HAIL_DIGEST)
    port_digest = port_dir / _HAIL_DIGEST
    port_digest.write_text(json.dumps(digests))
    assert dmin_runner.main(["compare", str(oracle_dir), str(port_dir)]) == 0

    table = resampled["ltable"]
    cell = np.unravel_index(table.argmax(), table.shape)
    table[cell] = np.nextafter(table[cell], np.inf)
    port_digest.write_text(json.dumps(dmin_runner.resampled_digests(resampled)))
    assert dmin_runner.main(["compare", str(oracle_dir), str(port_dir)]) == 4


@pytest.mark.parametrize("species", _SPECIES)
def test_iteration_and_fill_diagnostics_bitwise(species):
    _, counts, before_fill = dmin._lookupcreate(species)
    with np.load(_BANK / f"dmin_{species}.npz", allow_pickle=False) as ref:
        _assert_bits(counts, ref["counts"], "calls per table cell")
        misses = (before_fill < dmin._MISS_THRESH).astype(np.int64)
        _assert_bits(misses, ref["miss_mask"], "missing cells before correction")


@pytest.mark.parametrize("helper", _HELPERS)
def test_private_helper_bitwise(helper):
    fn = getattr(dmin, helper)
    with np.load(_BANK / "dmin_helpers.npz", allow_pickle=False) as ref:
        actual = [fn(*row) for row in ref[f"in_{helper}"]]
        _assert_bits(actual, ref[f"out_{helper}"], helper)


def test_locate_bitwise():
    with np.load(_BANK / "dmin_helpers.npz", allow_pickle=False) as ref:
        points = ref["in_locate"]
        actual = [[dmin.locate(axis, x) for x in points] for axis in ref["in_locate_axis"]]
        _assert_bits(actual, ref["out_locate"], "locate")


def test_filebase_bitwise():
    with np.load(_BANK / "dmin_filebase.npz", allow_pickle=False) as ref:
        actual = []
        for buf, n, geometry in zip(ref["in_basename"], ref["in_basename_n"], ref["in_geometry"]):
            base = buf[:n].astype(np.uint8).tobytes().decode("ascii")
            name = dmin.get_filebase_dmin_lut_file(base, dict(zip(_GEOMETRY, geometry)))
            actual.append(np.frombuffer(name.ljust(300).encode("ascii"), dtype=np.uint8).astype(np.int64))
        _assert_bits(actual, ref["out_filebase"], "fraction, signed widths and fixed-length basename")


def test_mutated_parameter_fails_the_oracle_comparator(dmin_runner, monkeypatch, tmp_path):
    fixture = "dmin_helpers.npz"
    oracle_dir = tmp_path / "oracle"
    port_dir = tmp_path / "port"
    oracle_dir.mkdir()
    port_dir.mkdir()
    shutil.copyfile(_BANK / fixture, oracle_dir / fixture)
    with np.load(_BANK / fixture, allow_pickle=False) as ref:
        arrays = dict(ref)
    tk = arrays["in_conduct_air"][:, 0]
    arrays["out_conduct_air"] = np.array([dmin.conduct_air(t) for t in tk])
    np.savez(port_dir / fixture, **arrays)
    assert dmin_runner.main(["compare", str(oracle_dir), str(port_dir)]) == 0

    monkeypatch.setattr(dmin, "_CONDUCT_AIR", dmin._CONDUCT_AIR * (1.0 + 2.0 ** -50))
    arrays["out_conduct_air"] = np.array([dmin.conduct_air(t) for t in tk])
    np.savez(port_dir / fixture, **arrays)
    assert dmin_runner.main(["compare", str(oracle_dir), str(port_dir)]) == 4
