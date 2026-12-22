"""CLI round-trip: the super-saturation guard is reachable in the RCE/CRM lane.

``run_rcemip_plane.py`` is the driver for the configuration that motivated the
whole uniform-guard change -- an RCEMIP initial sounding at ~140 % relative
humidity, which produced a persistent column-water drift. It offered
``--microphysics {kessler, sundqvist, ..., ml_emulator}`` but exposed NO flag
for ``hard_saturation_adjustment`` at all, for ANY scheme, so the guard could
only be enabled by editing code in the one lane where it is most needed.

These tests pin that the flags exist, thread onto the ACTIVE sub-config only,
are byte-identical when absent, and fail LOUDLY rather than sitting inert.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

_SRC = (pathlib.Path(__file__).resolve().parents[2]
        / "scripts/run/run_rcemip_plane.py")


def _load():
    """Import the driver by path (scripts/ is not an importable package)."""
    if "run_rcemip_plane" in sys.modules:
        return sys.modules["run_rcemip_plane"]
    spec = importlib.util.spec_from_file_location("run_rcemip_plane", _SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_rcemip_plane"] = mod
    spec.loader.exec_module(mod)
    return mod


# thompson is HARD_SAT_GUARD_EXEMPT now (the WRF port, vote K3); sundqvist
# too (the ccpp zhaocarr_gscond port, #2434)
GUARDED = ("morrison", "p3", "ml_emulator")
EXEMPT = ("sdm", "fast_sbm", "kessler", "seifert_beheng", "thompson",
          "sundqvist", "icon_cloudice", "icon_cloudice2mom")


@pytest.mark.parametrize("scheme", GUARDED)
def test_flag_threads_onto_the_active_subconfig(scheme):
    rcp = _load()
    cfg = rcp._build_microphysics_config(
        scheme, hard_saturation_adjustment=True)
    assert getattr(cfg, scheme).hard_saturation_adjustment is True
    # ... and ONLY the active scheme is touched: an inactive sub-config that
    # silently flipped would change behaviour on a later --microphysics switch.
    for other in cfg._fields:
        sub = getattr(cfg, other)
        if other != scheme and hasattr(sub, "hard_saturation_adjustment"):
            assert sub.hard_saturation_adjustment is False


@pytest.mark.parametrize("scheme", GUARDED)
def test_default_is_byte_identical_to_the_historical_builder(scheme):
    """No flags => the builder returns exactly what it always returned."""
    rcp = _load()
    assert (rcp._build_microphysics_config(scheme)
            == rcp._build_microphysics_config(
                scheme, hard_saturation_adjustment=False))
    assert getattr(
        rcp._build_microphysics_config(scheme),
        scheme).hard_saturation_adjustment is False


def test_float_overrides_round_trip():
    rcp = _load()
    cfg = rcp._build_microphysics_config(
        "morrison", hard_saturation_adjustment=True,
        hard_sat_adjust_threshold=1.25, hard_sat_max_heating_K=8.0)
    assert cfg.morrison.hard_sat_adjust_threshold == pytest.approx(1.25)
    assert cfg.morrison.hard_sat_max_heating_K == pytest.approx(8.0)


def test_float_override_without_the_gate_is_refused():
    """A threshold set without the boolean would be SILENTLY INERT (the schemes
    branch on a static ``if``), so it must raise, not no-op."""
    rcp = _load()
    with pytest.raises(ValueError, match="requires --hard-saturation-adjustment"):
        rcp._build_microphysics_config(
            "morrison", hard_sat_adjust_threshold=1.2)
    with pytest.raises(ValueError, match="requires --hard-saturation-adjustment"):
        rcp._build_microphysics_config(
            "morrison", hard_sat_max_heating_K=8.0)


# HARD_SAT_GUARD_EXEMPT schemes: refused when the config is built.
@pytest.mark.parametrize("scheme", EXEMPT)
def test_exempt_schemes_reject_the_flag_loudly(scheme):
    """Exempt schemes (HARD_SAT_GUARD_EXEMPT) refuse the guard flag via the
    SHARED helper when the config is built, never silently do nothing."""
    rcp = _load()
    # The CLI always forwards the flag, False by default: that must still build.
    assert (rcp._build_microphysics_config(scheme)
            == rcp._build_microphysics_config(
                scheme, hard_saturation_adjustment=False))
    with pytest.raises(ValueError, match="hard_saturation_adjustment"):
        rcp._build_microphysics_config(
            scheme, hard_saturation_adjustment=True)


def test_morrison_flavor_survives_the_guard_threading():
    """The morrison branch builds a bespoke sub-config (SAM flavor for the gSAM
    oracle); the guard must be layered ON TOP of it, not replace it."""
    rcp = _load()
    cfg = rcp._build_microphysics_config(
        "morrison", homogeneous_ice_nucleation=True,
        hard_saturation_adjustment=True)
    assert cfg.morrison.morrison_flavor == "sam"
    assert cfg.morrison.homogeneous_ice_nucleation is True
    assert cfg.morrison.hard_saturation_adjustment is True


def test_flags_round_trip_through_real_argv(monkeypatch):
    """End-to-end through ``parse_args()`` -- the parser is built inline, so
    this is the only way to prove the flags are actually WIRED to argv and not
    merely accepted as keyword arguments by the builder."""
    rcp = _load()
    monkeypatch.setattr(sys, "argv", [
        "run_rcemip_plane.py", "--microphysics", "morrison",
        "--hard-saturation-adjustment",
        "--hard-sat-adjust-threshold", "1.3",
        "--hard-sat-max-heating-k", "7.5",
    ])
    args = rcp.parse_args()
    assert args.hard_saturation_adjustment is True
    assert args.hard_sat_adjust_threshold == pytest.approx(1.3)
    assert args.hard_sat_max_heating_k == pytest.approx(7.5)

    # ... and the parsed values reach the sub-config the scheme reads.
    cfg = rcp._build_microphysics_config(
        args.microphysics, args.homogeneous_ice_nucleation,
        hard_saturation_adjustment=args.hard_saturation_adjustment,
        hard_sat_adjust_threshold=args.hard_sat_adjust_threshold,
        hard_sat_max_heating_K=args.hard_sat_max_heating_k)
    assert cfg.morrison.hard_saturation_adjustment is True
    assert cfg.morrison.hard_sat_adjust_threshold == pytest.approx(1.3)
    assert cfg.morrison.hard_sat_max_heating_K == pytest.approx(7.5)


def test_defaults_from_real_argv_leave_the_guard_off(monkeypatch):
    """Non-vacuity for the test above: with no flags the parsed defaults are
    off/None, so the round-trip is not passing on hardcoded values."""
    rcp = _load()
    monkeypatch.setattr(sys, "argv", ["run_rcemip_plane.py"])
    args = rcp.parse_args()
    assert args.hard_saturation_adjustment is False
    assert args.hard_sat_adjust_threshold is None
    assert args.hard_sat_max_heating_k is None


def test_param_lists_partition_the_cli_choices(monkeypatch):
    """The hardcoded lists above are exactly the config's guarded / exempt sets
    restricted to the driver's real --microphysics choices, and together cover
    every choice but 'none' (vote V1b): a scheme moving between the config
    sets, or a new CLI choice, turns this red instead of going untested."""
    import argparse

    from legoesm.atmosphere.physics.microphysics.config import (
        HARD_SAT_GUARD_EXEMPT, HARD_SAT_GUARD_SCHEMES)
    rcp = _load()
    seen = []
    real = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        seen.append(self)
        return real(self, *a, **k)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", grab)
    rcp.parse_args([])
    choices = set(next(a for p in seen for a in p._actions
                       if a.dest == "microphysics").choices)
    assert set(GUARDED) == set(HARD_SAT_GUARD_SCHEMES) & choices
    assert set(EXEMPT) == (set(HARD_SAT_GUARD_EXEMPT) & choices) - {"none"}
    assert set(GUARDED) | set(EXEMPT) == choices - {"none"}
    assert not set(GUARDED) & set(EXEMPT)


def test_none_scheme_still_returns_none():
    rcp = _load()
    assert rcp._build_microphysics_config("none") is None


@pytest.mark.parametrize("scheme,variant,slots", [
    ("icon_cloudice", "escomp", 5),
    ("icon_cloudice2mom", "escomp", 10), ("kessler", "icon", 3),
])
def test_icon_crm_driver_selects_kernel_and_slots(scheme, variant, slots):
    mod = _load()
    cfg = mod._build_microphysics_config(scheme, kessler_variant=variant)
    assert cfg.scheme == scheme
    assert mod.microphysics_n_tracers(scheme) == slots
    if scheme == "kessler":
        assert cfg.kessler.variant == "icon"
