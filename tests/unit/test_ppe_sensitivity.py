"""Direct tests for scripts/validate/amip_bias/ppe_sensitivity.py.

A synthetic manifest with a two-sided parameter, a one-sided (x2) parameter,
a DROPPED member and an unscored member: hi - lo must come out of the right
members, the control must sit at the production value with zero difference,
and the ranking must order by magnitude.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import pathlib

import pytest

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate"
      / "amip_bias" / "ppe_sensitivity.py")


@pytest.fixture
def sens():
    spec = importlib.util.spec_from_file_location("ppe_sensitivity", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(d, member, values, commit="abc", ctl_commit="abc"):
    (d / f"{member}.json").write_text(json.dumps({
        "member": member, "physics_version": commit,
        "ctl_physics_version": ctl_commit,
        "metrics": {k: {"model": 0.0, "member_minus_ctl": v}
                    for k, v in values.items()}}))


def _manifest():
    return [
        {"member": "a_lo", "scheme": "s", "param_key": "A", "value": 0.5,
         "production_value": 1.0, "bounds": [0.1, 2.0], "status": "ACTIVE"},
        {"member": "a_hi", "scheme": "s", "param_key": "A", "value": 2.0,
         "production_value": 1.0, "bounds": [0.1, 2.0], "status": "ACTIVE"},
        {"member": "b_x2", "scheme": "s", "param_key": "B", "value": 2.0,
         "production_value": 1.0, "bounds": [0.1, 5.0], "status": "ACTIVE"},
        {"member": "c_drop", "scheme": "s", "param_key": "C", "value": 2.0,
         "production_value": 1.0, "bounds": [0.1, 5.0], "status": "DROPPED"},
        {"member": "d_missing", "scheme": "s", "param_key": "D", "value": 2.0,
         "production_value": 1.0, "bounds": [0.1, 5.0], "status": "ACTIVE"},
    ]


def test_matrix_and_ranking(sens, tmp_path):
    sc = tmp_path / "scores"
    sc.mkdir()
    _row(sc, "a_lo", {"rsut@GLOBAL": -1.0, "clt@Sc Peru": 2.0})
    _row(sc, "a_hi", {"rsut@GLOBAL": 3.0, "clt@Sc Peru": None})
    _row(sc, "b_x2", {"rsut@GLOBAL": -10.0, "clt@Sc Peru": 1.0})
    _row(sc, "c_drop", {"rsut@GLOBAL": 99.0, "clt@Sc Peru": 99.0})
    params, skipped = sens.load_points(_manifest(), sc)
    assert set(params) == {"A", "B"}
    assert dict(skipped) == {"c_drop": "status 'DROPPED'", "d_missing": "no score row"}
    keys, rows = sens.sensitivity(params)
    csv_path, rank_path = sens.write_outputs(keys, rows, tmp_path / "out")
    got = {r["param_key"]: r for r in csv.DictReader(open(csv_path))}
    # two-sided: hi - lo between the members, the control in the middle ignored
    assert got["A"]["lo_member"] == "a_lo" and got["A"]["hi_member"] == "a_hi"
    assert float(got["A"]["rsut@GLOBAL"]) == pytest.approx(4.0)
    assert float(got["A"]["rsut@GLOBAL|lo"]) == pytest.approx(-1.0)
    assert got["A"]["clt@Sc Peru"] == ""            # undefined stays undefined
    # one-sided: the control (production value, difference 0) is the low end
    assert got["B"]["lo_member"] == "CONTROL"
    assert float(got["B"]["rsut@GLOBAL"]) == pytest.approx(-10.0)
    ranked = json.loads(open(rank_path).read())
    assert [p for p, _ in ranked["rsut@GLOBAL"]] == ["B", "A"]
    assert ranked["clt@Sc Peru"][-1] == ["A", None]


def test_row_without_control_difference_is_refused(sens, tmp_path):
    sc = tmp_path / "scores"
    sc.mkdir()
    _row(sc, "a_lo", {"rsut@GLOBAL": None})
    with pytest.raises(SystemExit, match="member_minus_ctl"):
        sens.load_points(_manifest()[:1], sc)


def test_mislabelled_row_is_refused(sens, tmp_path):
    sc = tmp_path / "scores"
    sc.mkdir()
    _row(sc, "a_hi", {"rsut@GLOBAL": 1.0})
    (sc / "a_lo.json").write_text((sc / "a_hi.json").read_text())
    with pytest.raises(SystemExit, match="row of"):
        sens.load_points(_manifest()[:1], sc)


def test_commit_mismatch_and_mixed_commits_are_refused(sens, tmp_path):
    sc = tmp_path / "scores"
    sc.mkdir()
    _row(sc, "a_lo", {"rsut@GLOBAL": 1.0}, commit="new", ctl_commit="old")
    with pytest.raises(SystemExit, match="vs control"):
        sens.load_points(_manifest()[:1], sc)
    _row(sc, "a_lo", {"rsut@GLOBAL": 1.0}, commit="old", ctl_commit="old")
    _row(sc, "a_hi", {"rsut@GLOBAL": 2.0}, commit="new", ctl_commit="new")
    _row(sc, "b_x2", {"rsut@GLOBAL": 3.0}, commit="new", ctl_commit="new")
    mixed = {}
    params, skipped = sens.load_points(_manifest()[:3], sc, mixed)
    assert set(params) == {"B"}                    # mixed parameter dropped
    assert mixed == {"A": [["a_lo", "old"], ["a_hi", "new"]]}
    assert dict(skipped)["a_hi"].endswith("two physics versions")


def test_csv_records_the_commit(sens, tmp_path):
    import csv
    sc = tmp_path / "scores"
    sc.mkdir()
    _row(sc, "a_lo", {"rsut@GLOBAL": 1.0}, commit="c1", ctl_commit="c1")
    params, _ = sens.load_points(_manifest()[:1], sc)
    keys, rows = sens.sensitivity(params)
    p, _ = sens.write_outputs(keys, rows, tmp_path / "out")
    assert next(csv.DictReader(open(p)))["physics_version"] == "c1"
