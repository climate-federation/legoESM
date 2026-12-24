"""Unit tests for ``scripts/experiment/validate_templates.py``.

Covers the metadata validator and the end-to-end template sweep: every shipped
template under ``config/templates/`` must load + resolve + pass
``validate_strict`` and carry a well-formed ``experiment:`` block, and a
deliberately malformed template must be reported as FAIL (not crash the sweep).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXP_DIR = _REPO_ROOT / "scripts" / "experiment"


@pytest.fixture(scope="module")
def vt():
    if str(_EXP_DIR) not in sys.path:
        sys.path.insert(0, str(_EXP_DIR))
    return importlib.import_module("validate_templates")


def test_meta_errors_accepts_well_formed(vt):
    meta = {"tier": "tier1", "complexity": "shallow_water", "extent": "global",
            "maturity": "run_tested", "description": "x", "data": []}
    assert vt._meta_errors(meta) == []


def test_meta_errors_flags_bad_tier_and_maturity(vt):
    errs = vt._meta_errors({"tier": "tier9", "complexity": "sw",
                            "maturity": "someday", "description": "x", "data": []})
    assert any("tier" in e for e in errs)
    assert any("maturity" in e for e in errs)


def test_meta_errors_flags_missing_fields_and_bad_data(vt):
    errs = vt._meta_errors({"tier": "tier1", "maturity": "run_tested",
                            "data": "not-a-list"})
    assert any("complexity" in e for e in errs)
    assert any("description" in e for e in errs)
    assert any("data" in e for e in errs)


_TEMPLATES = _REPO_ROOT / "config" / "templates"


def _shipped():
    paths = sorted(p for p in _TEMPLATES.rglob("*.yaml")
                   if not p.name.startswith("_"))
    assert paths, "no templates found to validate"
    return [pytest.param(p, id=str(p.relative_to(_TEMPLATES))) for p in paths]


@pytest.mark.parametrize("path", _shipped())
def test_shipped_template_validates(vt, path):
    r = vt.validate_template(path)
    assert r.ok, f"{r.rel_path}: {r.error}"


def _write_tmpl(vt, tmp_path, body: str):
    """Write a template under a tmp templates root and point the module at it."""
    root = tmp_path / "config" / "templates"
    (root / "x").mkdir(parents=True, exist_ok=True)
    f = root / "x" / "t.yaml"
    f.write_text(body)
    vt._DEFAULT_TEMPLATES = root
    return f


def test_complexity_must_match_resolved_model_type(vt, tmp_path):
    # The metadata declares nonhydrostatic but the FV3 duo recipe resolves
    # to hydrostatic. The validator must flag the wrong model.
    saved = vt._DEFAULT_TEMPLATES
    try:
        f = _write_tmpl(vt, tmp_path, (
            "experiment:\n  tier: tier2\n  complexity: nonhydrostatic\n  extent: global\n"
            "  maturity: run_tested\n  description: mismatch\n  data: []\n"
            "model:\n  type: atmosphere_only\n"
            "grid:\n  type: cubed_sphere\n  resolution: 36\n  n_levels: 26\n"
            "  vertical_coord: hybrid\n"
            "atmosphere:\n  dynamics: hydrostatic\n  discretization: fv3_duo\n  dt_seconds: 600\n"
            "time:\n  duration_hours: 24\n"
        ))
        r = vt.validate_template(f)
        assert r.ok is False and "model_type" in r.error
    finally:
        vt._DEFAULT_TEMPLATES = saved


def test_unknown_data_id_rejected(vt, tmp_path):
    # codex MEDIUM-2: experiment.data id absent from data_catalog.yaml -> FAIL.
    saved = vt._DEFAULT_TEMPLATES
    try:
        f = _write_tmpl(vt, tmp_path, (
            "experiment:\n  tier: tier3\n  complexity: hydrostatic\n  extent: global\n"
            "  maturity: init_only\n  description: bad data id\n"
            "  data: [no_such_dataset_xyz]\n"
            "model:\n  type: atmosphere_only\n"
            "grid:\n  type: cubed_sphere\n  resolution: 48\n  n_levels: 26\n"
            "  vertical_coord: sigma\n"
            "atmosphere:\n  dynamics: hydrostatic\n  discretization: fv3_duo\n  dt_seconds: 600\n"
            "time:\n  duration_hours: 24\n"
        ))
        r = vt.validate_template(f)
        assert r.ok is False and "data_catalog" in r.error
    finally:
        vt._DEFAULT_TEMPLATES = saved


def test_malformed_template_reported_not_crash(vt, tmp_path):
    # a template missing the experiment block + with a nonsense grid must be
    # reported FAIL, not raise.
    bad = tmp_path / "config" / "templates" / "bad" / "broken.yaml"
    bad.parent.mkdir(parents=True)
    bad.write_text("model:\n  type: atmosphere_only\ngrid:\n  type: not_a_grid\n")
    # point the module's templates-parent at tmp so rel_path resolves
    monkey = vt._DEFAULT_TEMPLATES
    try:
        vt._DEFAULT_TEMPLATES = tmp_path / "config" / "templates"
        r = vt.validate_template(bad)
    finally:
        vt._DEFAULT_TEMPLATES = monkey
    assert r.ok is False and r.error


def test_buildable_recipe_template_passes_build_check(vt, tmp_path):
    # Control for the build check: a dry Held-Suarez recipe on the lat-lon
    # C-grid lane builds, so a refusal above is not the check failing on all.
    saved = vt._DEFAULT_TEMPLATES
    try:
        f = _write_tmpl(vt, tmp_path, (
            "experiment:\n  tier: tier2\n  complexity: hydrostatic\n  extent: global\n"
            "  maturity: init_only\n  description: build control\n  data: []\n"
            "model:\n  type: atmosphere_only\n"
            "grid:\n  type: latlon\n  resolution: 8\n  n_levels: 4\n"
            "atmosphere:\n  dynamics: hydrostatic\n  discretization: latlon_cgrid\n"
            "  dt_seconds: 600\n"
            "physics:\n  forcing: held_suarez\n  convection: none\n"
            "  microphysics: none\n  turbulence: none\n  clouds: none\n"
            "  gravity_wave_drag: none\n  radiation: none\n"
            "surface:\n  rh_init: 0.0\n  bulk_scheme: none\n"
            "time:\n  duration_hours: 24\n"
        ))
        r = vt.validate_template(f)
        assert r.ok, r.error
    finally:
        vt._DEFAULT_TEMPLATES = saved


def test_build_time_refusal_is_reported(vt, tmp_path):
    # #2779: validate_strict passes a Held-Suarez recipe on the cubed sphere
    # (the pre-move 3d_idealized/held_suarez.yaml grid/dycore rows), the
    # dycore factory refuses it (first refusal: the energy fixer on fv3_duo).
    saved = vt._DEFAULT_TEMPLATES
    try:
        f = _write_tmpl(vt, tmp_path, (
            "experiment:\n  tier: tier2\n  complexity: hydrostatic\n  extent: global\n"
            "  maturity: init_only\n  description: cube refusal\n  data: []\n"
            "model:\n  type: atmosphere_only\n"
            "grid:\n  type: cubed_sphere\n  resolution: 36\n  n_levels: 26\n"
            "  vertical_coord: hybrid\n"
            "atmosphere:\n  dynamics: hydrostatic\n  dt_seconds: 600\n"
            "physics:\n  forcing: held_suarez\n  convection: none\n"
            "  microphysics: none\n  turbulence: none\n  clouds: none\n"
            "  gravity_wave_drag: none\n  radiation: none\n"
            "surface:\n  rh_init: 0.0\n  bulk_scheme: none\n"
            "time:\n  duration_hours: 24\n"
        ))
        r = vt.validate_template(f)
        assert not r.ok
        assert "run-path build failed" in r.error and "energy_fixer" in r.error
    finally:
        vt._DEFAULT_TEMPLATES = saved
