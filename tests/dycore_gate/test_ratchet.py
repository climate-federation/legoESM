"""Nothing in the gate's committed limits loosens against the protected base
branch (CI sets DYCORE_GATE_BASE_REF to the PR / merge-group base commit)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.dycore_gate.checks import check_ratchet

HERE = Path(__file__).parent
REPO = HERE.parents[1]
FILES = ("budgets.json", "momentum_budgets.json", "matrix_manifest.json")


def _base(ref: str, name: str):
    rel = f"tests/dycore_gate/{name}"
    proc = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=REPO,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        if "exists on disk, but not in" in proc.stderr or \
                "does not exist in" in proc.stderr:
            return None                     # first introduction of the file
        raise RuntimeError(f"git show {ref}:{rel} failed: {proc.stderr}")
    return json.loads(proc.stdout)


@pytest.mark.parametrize("name", FILES)
def test_no_loosening_against_base(name):
    ref = os.environ.get("DYCORE_GATE_BASE_REF")
    if not ref:
        pytest.skip("DYCORE_GATE_BASE_REF unset (CI sets it)")
    base = _base(ref, name)
    if base is None:
        pytest.skip(f"{name} not on {ref} yet (introducing commit)")
    head = json.loads((HERE / name).read_text())
    from tests.dycore_gate.test_budget_freeze import (
        FROZEN_ENERGY_UPGRADES, FROZEN_NEW_CASE_LIMITS,
        FROZEN_VARIANT_REBINDS)
    errs = check_ratchet(base, head, name, FROZEN_NEW_CASE_LIMITS,
                         FROZEN_VARIANT_REBINDS, FROZEN_ENERGY_UPGRADES)
    assert not errs, "\n".join(errs)


# ---- planted ---------------------------------------------------------------

BASE = {"probes": {"p": {"kind": "target", "mass_rel_max": 1e-13,
                         "energy_rel_max": 1e-9, "energy_diagnostic": "exact"}},
        "grids": {"g": {"cases": {"c": {
            "resolution": "T21",
            "conservation": {"mass": {"mode": "rel", "max": 1e-12,
                                      "measured": 0.0}},
            "identity": {"legoesm.x.Core|": 40},
            "artifacts": {
                "snapshots_latlon.npz": {"T_3d": [[2, 4, 8], 0, "<f8", None]},
                "mean_timeseries.csv": {"columns": ["step", "T"], "rows": 9,
                                        "nonfinite": {}, "ragged_rows": 0}},
            "range_waivers": {"snapshots_latlon.npz:T_3d": {
                "min": 99.7, "max": 292.0, "frac": 0.125,
                "bounds": [150.0, 350.0]}}}}}}}
_C = ("grids", "g", "cases", "c")


def _case(d):
    return d["grids"]["g"]["cases"]["c"]


@pytest.mark.parametrize("mutate,expect", [
    (lambda d: d["probes"]["p"].update(mass_rel_max=1e-12), "raised"),
    (lambda d: d["probes"]["p"].update(kind="legacy"), "weaker"),
    (lambda d: d["probes"].pop("p"), "removed"),
    (lambda d: d["grids"]["g"]["cases"]["c"].pop("conservation"), "removed"),
    (lambda d: d["grids"]["g"]["cases"]["c"]["conservation"]["mass"].update(
        max=1e-11, measured=1e-11), "raised"),
    (lambda d: d["grids"]["g"]["cases"]["c"].update(
        allowed_skip={"reason": "x", "note_prefix": "y"}), "new SKIP"),
    (lambda d: d["grids"]["g"]["cases"]["c"].update(resolution="T10"),
     "changed contract"),
    (lambda d: _case(d)["identity"].update({"legoesm.x.Core|": 1}),
     "identity changed"),
    (lambda d: _case(d)["range_waivers"]["snapshots_latlon.npz:T_3d"].update(
        frac=0.5), "waiver widened"),
    (lambda d: _case(d)["range_waivers"]["snapshots_latlon.npz:T_3d"].update(
        min=50.0), "waiver widened"),
    (lambda d: _case(d)["range_waivers"]["snapshots_latlon.npz:T_3d"].update(
        bounds=[100.0, 350.0]), "waiver widened"),
    (lambda d: _case(d)["range_waivers"].update(
        {"snapshots_native.npz:u": {"min": 0, "max": 900, "frac": 1,
                                    "bounds": [-200, 200]}}), "new range"),
    (lambda d: _case(d)["artifacts"]["snapshots_latlon.npz"].update(
        T_3d=[[2, 4, 8], 5, "<f8", "abc"]), "schema loosened"),
    (lambda d: _case(d)["artifacts"]["snapshots_latlon.npz"].update(
        T_3d=[[1, 4, 8], 0, "<f8", None]), "schema loosened"),
    (lambda d: _case(d)["artifacts"].pop("mean_timeseries.csv"),
     "no longer required"),
    (lambda d: _case(d)["artifacts"]["mean_timeseries.csv"].update(rows=1),
     "columns/rows changed"),
    (lambda d: _case(d)["artifacts"]["mean_timeseries.csv"].update(
        nonfinite={"T": [0, 1, 2]}), "allowance raised"),
])
def test_planted_ratchet_failures(mutate, expect):
    head = json.loads(json.dumps(BASE))
    mutate(head)
    errs = check_ratchet(BASE, head, "x")
    assert any(expect in e for e in errs), errs


def test_tightening_passes():
    head = json.loads(json.dumps(BASE))
    head["probes"]["p"]["mass_rel_max"] = 1e-14
    head["probes"]["q"] = {"kind": "target", "mass_rel_max": 1e-13}
    _case(head)["range_waivers"]["snapshots_latlon.npz:T_3d"].update(
        min=120.0, frac=0.05)
    assert check_ratchet(BASE, head, "x") == []
    _case(head).pop("range_waivers")                 # waiver fixed away
    assert check_ratchet(BASE, head, "x") == []


def test_planted_momentum_and_fp32_limits_cannot_loosen():
    base = json.loads((HERE / "momentum_budgets.json").read_text())
    assert check_ratchet(base, base, "x") == []
    for key in ("mass_rel_max", "energy_rel_max", "momentum_max"):
        head = json.loads(json.dumps(base))
        head["runs"]["pe_mpas.fp32.flow"][key] *= 2.0
        errs = check_ratchet(base, head, "x")
        assert len(errs) == 1 and "raised" in errs[0], errs
    head = json.loads(json.dumps(base))
    head["runs"]["pe_mpas.fp32.flow"]["deck"]["mass0"] *= 1.01
    head["runs"]["pe_mpas.fp64.flow"]["deck"]["energy0"] = [1.0]
    errs = check_ratchet(base, head, "x")
    assert len(errs) == 2 and all("changed" in e for e in errs), errs
    del head["runs"]["pe_mpas.fp32.flow"]
    assert any("removed" in e for e in check_ratchet(base, head, "x"))


def test_legacy_to_target_and_skip_to_pass_are_tightening():
    base = {"probes": {"p": {"kind": "legacy", "mass_rel_max": 1e-9,
                             "energy_rel_max": None,
                             "energy_diagnostic": "none"}},
            "grids": {"g": {"cases": {"s": {"resolution": "C36",
                                            "allowed_skip": {"reason": "r",
                                                             "skip_note": "n"}}}}}}
    head = json.loads(json.dumps(base))
    head["probes"]["p"].update(kind="target", mass_rel_max=1e-13,
                               energy_rel_max=1e-9, energy_diagnostic="exact")
    head["grids"]["g"]["cases"]["s"] = {
        "resolution": "C36", "artifacts": {"mean_timeseries.csv": {
            "columns": ["step"], "rows": 2, "nonfinite": {}, "ragged_rows": 0}}}
    assert check_ratchet(base, head, "x") == []


def test_planted_legacy_identity_transfer():
    base = {"probes": {"p": {"kind": "legacy", "mass_rel_max": 1e-9,
                             "measured": {"solver": "legoesm.x.Old",
                                          "variant": "T21 cfg=aaa"}}}}
    head = json.loads(json.dumps(base))
    head["probes"]["p"]["measured"]["solver"] = "legoesm.x.New"
    assert any("legacy identity changed" in e
               for e in check_ratchet(base, head, "x"))
    # a reviewed re-bind admits exactly its (old, new) variant pair
    rb = {"p": ("T21 cfg=aaa", "T21 cfg=bbb")}
    hv = json.loads(json.dumps(base))
    hv["probes"]["p"]["measured"]["variant"] = "T21 cfg=bbb"
    assert check_ratchet(base, hv, "x", None, rb) == []
    assert any("legacy identity changed" in e
               for e in check_ratchet(base, hv, "x"))
    hv["probes"]["p"]["measured"]["variant"] = "T21 cfg=ccc"
    assert any("legacy identity changed" in e
               for e in check_ratchet(base, hv, "x", None, rb))
    assert any("legacy identity changed" in e        # solver never re-bound
               for e in check_ratchet(base, head, "x", None,
                                      {"p": ("T21 cfg=aaa", "T21 cfg=aaa")}))
    head["probes"]["p"]["kind"] = "target"           # a new core: allowed
    head["probes"]["p"]["mass_rel_max"] = 1e-13
    assert check_ratchet(base, head, "x") == []


def test_planted_new_probe_cannot_be_legacy():
    base = {"probes": {"p": {"kind": "target", "mass_rel_max": 1e-13}}}
    head = json.loads(json.dumps(base))
    head["probes"]["q"] = {"kind": "legacy", "mass_rel_max": 1e-6}
    assert any("NEW probe cannot be legacy" in e
               for e in check_ratchet(base, head, "x"))


def test_planted_new_matrix_case_needs_a_reviewed_limit():
    base = {"grids": {"g": {"cases": {"sw/skip/none": {"allowed_skip": "x"}}}}}
    case = {"conservation": {"n_samples_baseline": 25, "t_end_days": 1.0,
                             "times_days": [i / 24 for i in range(25)],
                             "mass": {"mode": "rel", "max": 1e-12},
                             "energy": {"mode": "rel", "max": 0.5}},
            "artifacts": {"s.npz": {"h": [[4], 0, "float64", "x"]}}}
    for key in ("sw/new/none", "sw/skip/none"):     # new case; SKIP -> PASS
        head = {"grids": {"g": {"cases": {"sw/skip/none": {"allowed_skip": "x"},
                                          key: case}}}}
        assert any("no reviewed entry" in e
                   for e in check_ratchet(base, head, "x")), key
        rev = {f"g:{key}": {"mass": 1e-12, "energy": 0.01, "min_samples": 25,
                            "min_days": 1.0,
                            "mode": {"mass": "rel", "energy": "rel"}}}
        assert any("exceeds" in e for e in check_ratchet(base, head, "x", rev))
        rev[f"g:{key}"]["energy"] = 0.5
        assert check_ratchet(base, head, "x", rev) == [], key
        rev[f"g:{key}"]["min_samples"] = 100          # one-transition smoke
        assert any("minimum schedule" in e
                   for e in check_ratchet(base, head, "x", rev))
        rev[f"g:{key}"]["min_samples"] = 25
        rev[f"g:{key}"]["min_days"] = 2.0              # same samples, shorter
        assert any("model time" in e for e in check_ratchet(base, head, "x", rev))
        rev[f"g:{key}"]["min_days"] = 1.0
        late = json.loads(json.dumps(case))          # late start, short span
        late["conservation"]["times_days"] = [9.0 + i / 240 for i in range(25)]
        late["conservation"]["t_end_days"] = 10.0
        head["grids"]["g"]["cases"][key] = late
        assert any("model time" in e for e in check_ratchet(base, head, "x", rev))
        head["grids"]["g"]["cases"][key] = case
        rev[f"g:{key}"]["mode"] = {"mass": "rel", "energy": "abs"}
        assert any("drift mode" in e for e in check_ratchet(base, head, "x", rev))
        rev[f"g:{key}"]["mode"] = {"mass": "rel", "energy": "rel"}
        bad = json.loads(json.dumps(case))
        bad["artifacts"]["s.npz"]["h"][1] = 3           # non-finite cells
        head["grids"]["g"]["cases"][key] = bad
        assert any("non-finite" in e for e in check_ratchet(base, head, "x", rev))


def test_planted_new_grid_cases_need_reviewed_limits():
    """A whole new grid (not only a new case on an existing grid): each of
    its cases' first conservation budgets needs a reviewed entry."""
    base = {"grids": {"g": {"cases": {}}}}
    case = {"conservation": {"n_samples_baseline": 25, "t_end_days": 1.0,
                             "times_days": [i / 24 for i in range(25)],
                             "mass": {"mode": "rel", "max": 1e-12},
                             "energy": {"mode": "rel", "max": 0.5}},
            "artifacts": {"s.npz": {"h": [[4], 0, "float64", "x"]}}}
    head = {"grids": {"g": {"cases": {}},
                      "new": {"cases": {"pe/c/none": case}}}}
    assert any("/grids/new/cases/pe/c/none: first conservation budget" in e
               for e in check_ratchet(base, head, "x")), \
        check_ratchet(base, head, "x")
    rev = {"new:pe/c/none": {"mass": 1e-12, "energy": 0.5, "min_samples": 25,
                             "min_days": 1.0,
                             "mode": {"mass": "rel", "energy": "rel"}}}
    assert check_ratchet(base, head, "x", rev) == []


def test_planted_pending_improvement_removal_and_reintroduction():
    p = {"kind": "target", "pending_improvement": True, "mass_rel_max": 1e-9,
         "energy_rel_max": 1e-9, "energy_diagnostic": "proxy"}
    base = {"probes": {"p": dict(p)}}
    head = {"probes": {"p": {k: v for k, v in p.items()
                             if k != "pending_improvement"}}}
    assert check_ratchet(base, head, "x") == []          # removal: tightening
    errs = check_ratchet(head, base, "x")                # reintroduction
    assert any("pending_improvement: (re)introduced" in e for e in errs), errs


@pytest.mark.parametrize("b,h,ok", [
    ("proxy", "content", False), ("content", "proxy", False),
    ("exact", "proxy", False), ("proxy", "exact", True),
    ("none", "proxy", True), ("proxy", "proxy", True)])
def test_planted_energy_diagnostic_kind_is_bound(b, h, ok):
    base = {"probes": {"p": {"kind": "target", "energy_diagnostic": b}}}
    head = {"probes": {"p": {"kind": "target", "energy_diagnostic": h}}}
    assert (check_ratchet(base, head, "x") == []) is ok


@pytest.mark.parametrize("h,ok", [
    ([3.2e-8, 1.5e-8], True),           # te0_2d tightened
    ([3.2e-8, 1.7e-8], False),          # ... then restored to the old cap
    ([3.3e-8, 1.5e-8], False),          # H raised
    ([3.2e-8], False),                  # a component dropped
    ([3.2e-8, 1.5e-8, 1e-8], False),    # reshaped
])
def test_planted_energy_component_limits_ratchet_elementwise(h, ok):
    """Per-component FV3 energy limits (H, te0_2d) only tighten, element by
    element: restoring a tightened te0_2d to its earlier cap is refused even
    though the scalar energy_rel_max is untouched (codex round 3)."""
    base = {"probes": {"p": {"kind": "legacy", "energy_rel_max": 3.2e-8,
                             "energy_component_rel_max": [3.2e-8, 1.5e-8]}}}
    head = {"probes": {"p": {"kind": "legacy", "energy_rel_max": 3.2e-8,
                             "energy_component_rel_max": h}}}
    assert (check_ratchet(base, head, "x") == []) is ok


def test_planted_fv3_te_budget_is_ratcheted():
    """The per-case FV3 native-energy budget is shrink-only against the base:
    raising its limit (with its measured value), dropping it, or moving its
    frozen initial integral fails."""
    te = {"column": "total_energy_fv3_te", "mode": "rel", "measured": 1e-7,
          "max": 1.3e-7, "min": 5e-8, "x0": 1.0e24, "times_days": [0.0, 1.0]}
    base = {"grids": {"g": {"cases": {"c": {"fv3_te": dict(te)}}}}}
    for mut, expect in (
            (lambda c: c["fv3_te"].update(max=2e-7, measured=1.6e-7), "raised"),
            (lambda c: c.pop("fv3_te"), "removed"),
            (lambda c: c["fv3_te"].update(x0=2.0e24), "changed")):
        head = json.loads(json.dumps(base))
        mut(head["grids"]["g"]["cases"]["c"])
        assert any(expect in e for e in check_ratchet(base, head, "x")), expect
    head = json.loads(json.dumps(base))
    head["grids"]["g"]["cases"]["c"]["fv3_te"]["max"] = 1.1e-7   # tighter
    assert check_ratchet(base, head, "x") == []


def test_tc2_exact_contract_rebinds_do_not_exempt_siblings():
    """Only the two authorized exact old/new TC2 contracts may change."""
    from copy import deepcopy
    path = "/grids/icosahedral/cases/nonhydrostatic/legoesm_mountain_gap/height"
    energy = {"x0": 0.0, "max": 0.003, "measured": 0.002, "mode": "abs"}
    columns = ["step", "time_days", "mean_theta_prime"]
    case = {"conservation": {"energy": energy},
            "artifacts": {"mean_timeseries.csv": {
                "columns": columns, "rows": 26, "nonfinite": {},
                "ragged_rows": 0}}}
    base = {"grids": {"icosahedral": {"cases": {
        "nonhydrostatic/legoesm_mountain_gap/height": case}}}}
    head = deepcopy(base)
    hc = head["grids"]["icosahedral"]["cases"]["nonhydrostatic/legoesm_mountain_gap/height"]
    newer = {**energy, "max": 0.007, "measured": 0.005,
             "quantity": "mean_theta_prime", "units": "K", "role": "change_detector"}
    hc["conservation"]["energy"] = newer
    hc["artifacts"]["mean_timeseries.csv"]["columns"] = columns + ["total_energy"]
    rb = {path + "/conservation/energy": (energy, newer),
          path + "/artifacts/mean_timeseries.csv/columns": (
              columns, columns + ["total_energy"])}
    def check(b, h, r):
        return check_ratchet(b, h, "matrix_manifest.json", None, r)

    assert check(base, head, rb) == []
    assert check(base, head, {})
    for key in rb:
        wrong_old = {**rb, key: ({"wrong": True}, rb[key][1])}
        wrong_new = {**rb, key: (rb[key][0], {"wrong": True})}
        assert check(base, head, wrong_old)
        assert check(base, head, wrong_new)
    for field, value in [("rows", 1), ("ragged_rows", 1),
                         ("nonfinite", {"total_energy": [1]})]:
        bad = deepcopy(head)
        bad["grids"]["icosahedral"]["cases"]["nonhydrostatic/legoesm_mountain_gap/height"][
            "artifacts"]["mean_timeseries.csv"][field] = value
        assert check(base, bad, rb), field
    # The same exact pair cannot authorize a different case's change.
    for tree in (base, head):
        cases = tree["grids"]["icosahedral"]["cases"]
        cases["nonhydrostatic/dcmip_tc1/height"] = cases.pop(
            "nonhydrostatic/legoesm_mountain_gap/height")
    sibling = {k.replace("tc2", "tc1"): v for k, v in rb.items()}
    assert check(base, head, sibling)


def test_pending_target_identity_requires_the_exact_reviewed_pair():
    """Frozen pending debt has the same exact identity control as legacy debt."""
    from copy import deepcopy
    base = {"probes": {"p": {"kind": "target", "pending_improvement": True,
                             "measured": {"solver": "legoesm.x.Core",
                                          "variant": "old"}}}}
    head = deepcopy(base)
    head["probes"]["p"]["measured"]["variant"] = "new"
    correct = {"p": ("old", "new")}
    assert check_ratchet(base, head, "budgets.json", None, correct) == []
    for wrong in ({}, {"p": ("wrong", "new")}, {"p": ("old", "wrong")}):
        assert any("pending target identity changed" in e
                   for e in check_ratchet(base, head, "budgets.json", None, wrong))
    head["probes"]["p"]["measured"]["solver"] = "legoesm.x.Other"
    assert any("pending target identity changed" in e
               for e in check_ratchet(base, head, "budgets.json", None, correct))
    # Removing inherited debt and meeting the ordinary target remains allowed.
    del head["probes"]["p"]["pending_improvement"]
    assert check_ratchet(base, head, "budgets.json") == []


def _upgrade_pair():
    base = {"probes": {"p": {
        "kind": "legacy", "mass_rel_max": 1e-13, "energy_rel_max": 1e-13,
        "energy_diagnostic": "content",
        "measured": {"solver": "legoesm.x.Core", "variant": "v"},
        "deck": {"n_steps": 20, "dt": 600.0, "mass0": 1.0,
                 "energy0": [2.0, 3.0]}}}}
    head = json.loads(json.dumps(base))
    hp = head["probes"]["p"]
    hp.update(energy_diagnostic="exact", energy_rel_max=2.5e-8,
              energy_component_rel_max=[2.5e-8, 1e-13, 1e-13])
    hp["deck"]["energy0"] = [-8.0, 2.0, 3.0]
    rev = {"p": {"energy0": [-8.0, 2.0, 3.0], "energy_rel_max": 2.5e-8,
                 "energy_component_rel_max": [2.5e-8, 1e-13, 1e-13],
                 "schedule": {"n_steps": 20, "dt": 600.0},
                 "identity": ["legoesm.x.Core", "v"],
                 "mass0": {"base": 1.0, "head": 1.0}}}
    _review_source(rev, base)
    return base, head, rev


def _review_source(rev, base):
    """The reviewed source = the base's current energy fields."""
    b = base["probes"]["p"]
    rev["p"]["base"] = {
        "energy_diagnostic": b.get("energy_diagnostic"),
        "energy_rel_max": b.get("energy_rel_max"),
        "energy_component_rel_max": b.get("energy_component_rel_max"),
        "energy0": b["deck"]["energy0"]}


def test_planted_reviewed_energy_upgrade_refreezes_only_energy():
    """A reviewed content/proxy -> exact upgrade re-freezes the energy
    limits and deck energy0 (a different quantity); without the review, a
    raised limit or a changed energy0 still fails, and every other leaf
    (mass, schedule) keeps ratcheting through an admitted upgrade."""
    base, head, rev = _upgrade_pair()
    assert check_ratchet(base, head, "x", None, None, rev) == []
    errs = check_ratchet(base, head, "x")
    assert any("raised" in e for e in errs), errs
    assert any("changed deck" in e for e in errs), errs
    for mut, expect in (
            (lambda p: p.update(energy_rel_max=3e-8), "above the reviewed"),
            (lambda p: p["energy_component_rel_max"].__setitem__(1, 1e-12),
             "component limits"),
            (lambda p: p["deck"].update(energy0=[-9.0, 2.0, 3.0]),
             "not the reviewed"),
            (lambda p: p.update(mass_rel_max=1e-12), "raised"),
            (lambda p: p["deck"].update(n_steps=10), "changed schedule"),
            (lambda p: p.update(energy_diagnostic="proxy"), "weaker")):
        h = json.loads(json.dumps(head))
        mut(h["probes"]["p"])
        errs = check_ratchet(base, h, "x", None, None, rev)
        assert any(expect in e for e in errs), (expect, errs)
    # a base tightened BELOW the reviewed retained heat/salt caps (its
    # scalar or one component) still binds, and a changed retained
    # fingerprint fails
    # (a) a base changed since the review is not waived at all
    for mut in (lambda p: p.update(energy_rel_max=1e-14),
                lambda p: p.update(energy_component_rel_max=[5e-14, 1e-13]),
                lambda p: p["deck"].update(energy0=[2.1, 3.0])):
        b3 = json.loads(json.dumps(base))
        mut(b3["probes"]["p"])
        errs = check_ratchet(b3, head, "x", None, None, rev)
        assert any("not the reviewed source" in e for e in errs), errs
    # (c) a different schedule (both sides) or head identity is not the
    # reviewed calibration
    for mut in (lambda x: x["deck"].update(n_steps=10),
                lambda x: x["deck"].update(dt=300.0)):
        b3, h3 = json.loads(json.dumps(base)), json.loads(json.dumps(head))
        mut(b3["probes"]["p"]); mut(h3["probes"]["p"])
        errs = check_ratchet(b3, h3, "x", None, None, rev)
        assert any("schedule or identity" in e for e in errs), errs
    h3 = json.loads(json.dumps(head))
    h3["probes"]["p"]["measured"]["variant"] = "w"
    errs = check_ratchet(base, h3, "x", None, None, rev)
    assert any("schedule or identity" in e for e in errs), errs
    # (c2) a different initial mass (both sides, or either side) than the
    # reviewed decks' is not the reviewed calibration either
    for sides in ((True, True), (True, False), (False, True)):
        b3, h3 = json.loads(json.dumps(base)), json.loads(json.dumps(head))
        for on, x in zip(sides, (b3, h3)):
            if on:
                x["probes"]["p"]["deck"]["mass0"] = 1.1
        errs = check_ratchet(b3, h3, "x", None, None, rev)
        assert any("mass0 is not the reviewed" in e for e in errs), \
            (sides, errs)
    r3 = json.loads(json.dumps(rev))
    r3["p"].pop("mass0")
    errs = check_ratchet(base, head, "x", None, None, r3)
    assert any("mass0 is not the reviewed" in e for e in errs), errs
    # (d) a content upgrade without reviewed components is refused
    r3 = json.loads(json.dumps(rev))
    r3["p"]["energy_component_rel_max"] = None
    h3 = json.loads(json.dumps(head))
    h3["probes"]["p"].pop("energy_component_rel_max")
    errs = check_ratchet(base, h3, "x", None, None, r3)
    assert any("needs reviewed component" in e for e in errs), errs
    # (e) energy0 must be the reviewed one bitwise
    h3 = json.loads(json.dumps(head))
    h3["probes"]["p"]["deck"]["energy0"] = [-8.0 * (1 + 1e-12), 2.0, 3.0]
    errs = check_ratchet(base, h3, "x", None, None, rev)
    assert any("not the reviewed" in e for e in errs), errs
    # (b) even a review OF such a base cannot loosen the retained ones
    for mut, expect in (
            (lambda p: p.update(energy_rel_max=1e-14),
             "retained content component"),
            (lambda p: p.update(energy_component_rel_max=[5e-14, 1e-13]),
             "retained content component"),
            (lambda p: p["deck"].update(energy0=[2.1, 3.0]),
             "retained content energy0")):
        b3 = json.loads(json.dumps(base))
        mut(b3["probes"]["p"])
        r3 = json.loads(json.dumps(rev))
        _review_source(r3, b3)
        errs = check_ratchet(b3, head, "x", None, None, r3)
        assert any(expect in e for e in errs), (expect, errs)
    # tighter than reviewed: fine
    h = json.loads(json.dumps(head))
    h["probes"]["p"]["energy_rel_max"] = 2e-8
    h["probes"]["p"]["energy_component_rel_max"][0] = 2e-8
    assert check_ratchet(base, h, "x", None, None, rev) == []
    # an already-exact base is not an upgrade: ordinary rules
    b2 = json.loads(json.dumps(base))
    b2["probes"]["p"]["energy_diagnostic"] = "exact"
    assert check_ratchet(b2, head, "x", None, None, rev) != []


def test_planted_upgrade_without_reviewed_components_keeps_them():
    """An upgrade entry with no reviewed component limits re-freezes only
    the scalar limit and energy0: the base's component limits still ratchet
    (removing or raising them fails)."""
    base, head, rev = _upgrade_pair()
    # a PROXY base with components (as nh_cubed_sphere): a content base
    # must review its components (planted above)
    base["probes"]["p"]["energy_diagnostic"] = "proxy"
    base["probes"]["p"]["energy_component_rel_max"] = [1e-13, 1e-13]
    base["probes"]["p"]["deck"]["energy0"] = [2.0, 3.0]
    rev["p"]["energy_component_rel_max"] = None
    _review_source(rev, base)
    for comps, ok in (([1e-13, 1e-13, 1e-13], False), (None, False),
                      ([1e-13, 1e-13], True), ([1e-13, 1e-12], False)):
        h = json.loads(json.dumps(head))
        if comps is None:
            h["probes"]["p"].pop("energy_component_rel_max")
        else:
            h["probes"]["p"]["energy_component_rel_max"] = comps
        assert (check_ratchet(base, h, "x", None, None, rev) == []) is ok, \
            comps
