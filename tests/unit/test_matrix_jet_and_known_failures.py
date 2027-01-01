"""Gates for the Held-Suarez jet-strength floor (#1028) and the matrix
known-failures / XFAIL registry (#1029).

Pure-Python logic tests on the matrix-runner helpers — no dycore run, no x64
needed. Spec-load the script the same way the modon-catalog gate does so the
import stays sys.path-clean.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_matrix_module():
    script = (Path(__file__).resolve().parents[2]
              / "scripts" / "matrix" / "run_atmosphere_test_matrix.py")
    name = "_jet_known_failures_matrix_unit"
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


mod = _load_matrix_module()


# --- #1028 jet-strength floor ------------------------------------------------

def test_jet_floor_fails_dead_full_run():
    """Full Held-Suarez run below the jet floor -> FAIL (the cd-grid cube case)."""
    ok, notes = mod._apply_jet_strength_floor(True, "n", 7.3, "held_suarez", 200.0)
    assert ok is False and "DEAD JET" in notes


def test_jet_floor_passes_healthy_full_run():
    """Healthy jet (spectral/latlon/ico reach 27-66 m/s) keeps PASS."""
    ok, notes = mod._apply_jet_strength_floor(True, "n", 41.0, "held_suarez", 200.0)
    assert ok is True and notes == "n"


def test_jet_floor_catches_nan():
    ok, _ = mod._apply_jet_strength_floor(True, "n", float("nan"), "held_suarez", 200.0)
    assert ok is False


def test_jet_floor_skips_quick_and_topo():
    """Quick runs (jet not spun up) and the topo case are NOT gated."""
    # quick run: too short to judge -> unchanged
    assert mod._apply_jet_strength_floor(True, "n", 5.0, "held_suarez", 30.0) == (True, "n")
    # topo case (may blow up first; #1029) -> unchanged even at full duration
    assert mod._apply_jet_strength_floor(True, "n", 5.0, "held_suarez_topo", 200.0) == (True, "n")


def test_jet_floor_idempotent_on_failed():
    """A run already FAILed upstream stays FAILed."""
    ok, _ = mod._apply_jet_strength_floor(False, "n", 41.0, "held_suarez", 200.0)
    assert ok is False


# --- #1029 known-failures registry ------------------------------------------

def _tc(case, grid, vert):
    return mod.TestCase("hydrostatic", case, grid, "72x144", vert, 200, 2)


def test_latlon_topo_no_longer_waived():
    """#1029 resolved by selecting sb81_theta; a blow-up must now be a red FAIL."""
    assert ("held_suarez_topo", "latlon", "hybrid") not in mod.KNOWN_FAILURES


_BLOWUP = "mass drift=nan, max|v|=nan; BLOWUP: state non-finite (NaN/Inf)"
_KEY = ("held_suarez_topo", "latlon", "hybrid")
_ENTRY = {"issue": "#1029", "min_days": 100.0, "expect_note": "BLOWUP"}


def test_known_failure_waives_only_the_reproduced_blowup(monkeypatch):
    """Full run: the tagged blow-up FAIL -> XFAIL; every other status/cause is
    NOT masked (codex rounds 1+2). Synthetic entry: the registry mechanism is
    kept even while the registry is empty."""
    monkeypatch.setitem(mod.KNOWN_FAILURES, _KEY, _ENTRY)
    tc = _tc("held_suarez_topo", "latlon", "hybrid")
    assert mod._apply_known_failure(tc, "FAIL", 200.0, _BLOWUP) == "XFAIL"
    # differently-caused full-run FAIL (no BLOWUP tag) stays red -> exit-gated
    assert mod._apply_known_failure(tc, "FAIL", 200.0, "mass drift=1e-3") == "FAIL"
    assert mod._apply_known_failure(tc, "ERROR", 200.0, _BLOWUP) == "ERROR"  # infra stays red
    assert mod._apply_known_failure(tc, "PASS", 200.0, "n") == "XPASS"       # fixed -> alert
    assert mod._apply_known_failure(tc, "SKIP", 200.0, _BLOWUP) == "SKIP"


def test_known_failure_short_run_reports_true_status(monkeypatch):
    """Quick 2-day run never reaches the blow-up step -> no spurious XFAIL/XPASS."""
    monkeypatch.setitem(mod.KNOWN_FAILURES, _KEY, _ENTRY)
    tc = _tc("held_suarez_topo", "latlon", "hybrid")
    for s in ("PASS", "FAIL", "ERROR", "SKIP"):
        assert mod._apply_known_failure(tc, s, 2.0, _BLOWUP) == s


def test_known_failure_passthrough_for_unregistered():
    tc = _tc("held_suarez", "cubed_sphere", "hybrid")   # not registered
    for s in ("PASS", "FAIL", "ERROR", "SKIP"):
        assert mod._apply_known_failure(tc, s, 200.0, _BLOWUP) == s


# --- Held-Suarez wind ceiling ------------------------------------------------

def test_held_suarez_wind_ceiling_uses_the_peak_and_catches_nan():
    f = mod._apply_held_suarez_wind_ceiling
    assert f(True, "n", [0.0, 35.2, 30.0], "gray") == (True, "n")
    assert f(True, "n", [150.0], "gray") == (True, "n")
    # an excursion that recovers before the end still fails
    ok, notes = f(True, "n", [10.0, 731.0, 20.0], "gray")
    assert not ok and "WIND CEILING" in notes and "731.0" in notes
    assert not f(True, "n", [10.0, float("nan"), 20.0], "gray")[0]
    assert not f(True, "n", [], "gray")[0]
    assert not f(False, "n", [10.0], "gray")[0]
    # any label but rrtmgp runs the Held-Suarez forcing
    assert not f(True, "n", [731.0], "Gray")[0]
    # real-radiation rows are not idealised: unchanged
    assert f(True, "n", [731.0], "rrtmgp") == (True, "n")


@pytest.mark.parametrize("runner, case", [
    ("run_held_suarez", "held_suarez"), ("run_held_suarez", "held_suarez_topo"),
    ("run_amip", "amip")])
def test_wind_ceiling_is_applied_to_the_recorded_wind(
        monkeypatch, tmp_path, runner, case):
    """The spectral row: its blow-up metric is a temperature (~280), so the
    ceiling must see the wind series, not that metric."""
    class Seen(Exception):
        pass

    def ceiling(ok, notes, series, radiation):
        raise Seen(list(series), radiation)

    real = mod._run_timeloop
    monkeypatch.setattr(mod, "_run_timeloop", lambda step, state, dt, n, *a, **k:
                        real(lambda s, _dt: s, state, dt, 2, *a[:3], 1, *a[4:], **k))
    monkeypatch.setattr(mod, "_apply_held_suarez_wind_ceiling", ceiling)
    tc = next(t for t in mod._build_test_matrix()
              if t.case == case and t.grid_type == "spectral")
    with pytest.raises(Seen) as seen:
        getattr(mod, runner)(tc, tmp_path, 1.0)
    series, radiation = seen.value.args
    assert len(series) >= 2 and max(series) < 1.0 and radiation == "gray"
