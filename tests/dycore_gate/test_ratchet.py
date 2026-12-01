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
FILES = ("budgets.json", "matrix_manifest.json")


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
    errs = check_ratchet(base, head, name)
    assert not errs, "\n".join(errs)


# ---- planted ---------------------------------------------------------------

BASE = {"probes": {"p": {"kind": "target", "mass_rel_max": 1e-13,
                         "energy_rel_max": 1e-9, "energy_diagnostic": "exact"}},
        "grids": {"g": {"cases": {"c": {"resolution": "T21", "conservation": {
            "mass": {"mode": "rel", "max": 1e-12, "measured": 0.0}}}}}}}


@pytest.mark.parametrize("mutate,expect", [
    (lambda d: d["probes"]["p"].update(mass_rel_max=1e-12), "raised"),
    (lambda d: d["probes"]["p"].update(kind="legacy"), "changed contract"),
    (lambda d: d["probes"].pop("p"), "removed"),
    (lambda d: d["grids"]["g"]["cases"]["c"].pop("conservation"), "removed"),
    (lambda d: d["grids"]["g"]["cases"]["c"]["conservation"]["mass"].update(
        max=1e-11, measured=1e-11), "raised"),
    (lambda d: d["grids"]["g"]["cases"]["c"].update(
        allowed_skip={"reason": "x", "note_prefix": "y"}), "new SKIP"),
    (lambda d: d["grids"]["g"]["cases"]["c"].update(resolution="T10"),
     "changed contract"),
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
    assert check_ratchet(BASE, head, "x") == []
