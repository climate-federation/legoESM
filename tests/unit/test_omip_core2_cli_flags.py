"""run_omip_core2.py CLI flags for short-run / synthetic testing.

Pins the three orchestration flags the ocean-runners tripole lane relies
on (legoESM-ocean-runners patch 002, contributed upstream): short runs on
a day budget without abusing ``--smoke``, explicit opt-in synthetic
forcing, and a forcing amplitude knob.  All three must parse with the
documented defaults; before the flags existed, argparse rejected them
(SystemExit 2) — these tests fail against that parser.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "run" / "run_omip_core2.py"


def _parser():
    spec = importlib.util.spec_from_file_location("run_omip_core2_cli", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._build_arg_parser()


def test_synthetic_forcing_flag_default_off_and_opt_in() -> None:
    """--synthetic-forcing defaults to False; the flag opts in.

    Default-off is the NEMO-faithful contract: a silent synthetic fallback
    would corrupt the comparison invisibly, so synthetic data must be an
    explicit choice.
    """
    parser = _parser()
    args = parser.parse_args([])
    assert args.synthetic_forcing is False
    args = parser.parse_args(["--synthetic-forcing"])
    assert args.synthetic_forcing is True


def test_forcing_scale_flag_default_one() -> None:
    """--forcing-scale defaults to 1.0 (unscaled) and parses a float."""
    parser = _parser()
    args = parser.parse_args([])
    assert args.forcing_scale == 1.0
    args = parser.parse_args(["--forcing-scale", "0.5"])
    assert args.forcing_scale == 0.5


def test_days_flag_overrides_years_and_smoke_budget() -> None:
    """--days defaults to None (fall back to --years / --smoke); when set
    it carries the run budget (main(): days > smoke > years)."""
    parser = _parser()
    args = parser.parse_args([])
    assert args.days is None
    args = parser.parse_args(["--smoke", "--days", "30"])
    assert args.days == 30.0


def test_runoff_depth_nemo_levels_flag_default_off() -> None:
    """--runoff-depth-nemo-levels defaults to False (fractional spread kept);
    the flag opts into NEMO's whole-level nk_rnf spread."""
    parser = _parser()
    assert parser.parse_args([]).runoff_depth_nemo_levels is False
    args = parser.parse_args(["--runoff-depth-nemo-ini", "--runoff-depth-nemo-levels"])
    assert args.runoff_depth_nemo_levels is True and args.runoff_depth_nemo_ini is True


def test_barotropic_diffusion_book_transport_flag() -> None:
    """None keeps the config default (booked); --no-... selects the old behaviour."""
    parser = _parser()
    assert parser.parse_args([]).barotropic_diffusion_book_transport is None
    assert parser.parse_args(
        ["--barotropic-diffusion-book-transport"]).barotropic_diffusion_book_transport is True
    assert parser.parse_args(
        ["--no-barotropic-diffusion-book-transport"]).barotropic_diffusion_book_transport is False


def test_cube_tracer_constant_preserving_flag() -> None:
    """None keeps the config default (constant-preserving); --no-... selects the old operator."""
    parser = _parser()
    assert parser.parse_args([]).cube_tracer_constant_preserving is None
    assert parser.parse_args(
        ["--cube-tracer-constant-preserving"]).cube_tracer_constant_preserving is True
    assert parser.parse_args(
        ["--no-cube-tracer-constant-preserving"]).cube_tracer_constant_preserving is False


def test_cube_tracer_diffusion_no_flux_flag() -> None:
    """None keeps the config default (no-flux coast); --no-... selects the old Laplacian."""
    parser = _parser()
    assert parser.parse_args([]).cube_tracer_diffusion_no_flux is None
    assert parser.parse_args(
        ["--cube-tracer-diffusion-no-flux"]).cube_tracer_diffusion_no_flux is True
    assert parser.parse_args(
        ["--no-cube-tracer-diffusion-no-flux"]).cube_tracer_diffusion_no_flux is False
