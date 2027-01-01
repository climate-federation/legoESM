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

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "run" / "run_omip_core2.py"


def _module():
    spec = importlib.util.spec_from_file_location("run_omip_core2_cli", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parser():
    return _module()._build_arg_parser()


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


def test_coriolis_energy_conserving_flags_parse() -> None:
    """None keeps the config default; each flag selects its value."""
    parser = _parser()
    a = parser.parse_args([])
    assert a.coriolis_baroclinic_operator is None and a.coriolis_energy_conserving is None
    assert a.frictional_heating is None
    assert parser.parse_args(["--no-frictional-heating"]).frictional_heating is False
    a = parser.parse_args(["--coriolis-baroclinic-operator", "energy_conserving",
                           "--coriolis-energy-conserving"])
    assert a.coriolis_baroclinic_operator == "energy_conserving"
    assert a.coriolis_energy_conserving is True
    a = parser.parse_args(["--coriolis-baroclinic-operator", "four_point",
                           "--no-coriolis-energy-conserving"])
    assert a.coriolis_baroclinic_operator == "four_point"
    assert a.coriolis_energy_conserving is False


def test_coriolis_energy_conserving_flags_reach_both_builders() -> None:
    """Both the tripole and lat-lon builder calls pass the two flags and the
    frictional heating (the MPAS one the latter), and each builder puts them in its
    config override map."""
    import ast
    import inspect
    src = _SCRIPT.read_text()
    tree = ast.parse(src)
    lat_lon = {"coriolis_baroclinic_operator", "coriolis_energy_conserving",
               "frictional_heating"}
    for builder, wanted in (("build_tripole", lat_lon), ("build_latlon_bathy", lat_lon),
                            ("build_mpas_ocean", {"frictional_heating"})):
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == builder]
        assert calls, builder
        for c in calls:
            kw = {k.arg: ast.unparse(k.value) for k in c.keywords}
            for w in wanted:
                assert kw.get(w) == f"args.{w}", (builder, w)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == builder)
        body = ast.unparse(fn)
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        for w in wanted:
            assert w in params, (builder, w)
            assert f"('{w}', {w})" in body, (builder, w)
        # --no-coriolis-energy-conserving (False) must survive the override filter
        assert "if v is not None}" in body, builder


def test_cube_tracer_diffusion_no_flux_flag() -> None:
    """None keeps the config default (no-flux coast); --no-... selects the old Laplacian."""
    parser = _parser()
    assert parser.parse_args([]).cube_tracer_diffusion_no_flux is None
    assert parser.parse_args(
        ["--cube-tracer-diffusion-no-flux"]).cube_tracer_diffusion_no_flux is True
    assert parser.parse_args(
        ["--no-cube-tracer-diffusion-no-flux"]).cube_tracer_diffusion_no_flux is False


def test_yaml_config_cannot_undo_the_coriolis_flags() -> None:
    """--config ocean.* is applied after the builders: a YAML resolving either
    flag to another value is refused; agreeing or absent YAML passes."""
    from types import SimpleNamespace

    from legoesm.ocean.state import LatLonCGridOceanConfig
    mod = _module()
    base = LatLonCGridOceanConfig()
    on = base.replace_flat(coriolis_baroclinic_operator="energy_conserving",
                           coriolis_energy_conserving=True)
    args = SimpleNamespace(coriolis_baroclinic_operator="energy_conserving",
                           coriolis_energy_conserving=True)
    mod.reject_yaml_undoing_coriolis_flags(args, on)
    mod.reject_yaml_undoing_coriolis_flags(
        SimpleNamespace(coriolis_baroclinic_operator=None,
                        coriolis_energy_conserving=None), base)
    with pytest.raises(ValueError, match="conflicts with --config"):
        mod.reject_yaml_undoing_coriolis_flags(
            SimpleNamespace(coriolis_baroclinic_operator=None,
                            coriolis_energy_conserving=None, frictional_heating=False),
            base.replace_flat(frictional_heating=True))
    for undo in (dict(coriolis_baroclinic_operator="four_point"),
                 dict(coriolis_energy_conserving=False)):
        with pytest.raises(ValueError, match="conflicts with --config"):
            mod.reject_yaml_undoing_coriolis_flags(args, on.replace_flat(**undo))
    src = _SCRIPT.read_text()
    assert ("reject_yaml_undoing_coriolis_flags(args, _yaml_resolved)" in src
            and src.index("reject_yaml_undoing_coriolis_flags(args, _yaml_resolved)")
            < src.index("grid, z_coord, _yaml_resolved,"))


@pytest.mark.parametrize("flag", [["--coriolis-baroclinic-operator", "energy_conserving"],
                                  ["--no-coriolis-energy-conserving"]])
def test_coriolis_flags_refused_off_the_latlon_family(monkeypatch, flag) -> None:
    import sys
    monkeypatch.setattr(sys, "argv", ["run_omip_core2.py", "--grid", "mpas", *flag])
    with pytest.raises(SystemExit, match="wired for --grid tripole and latlon_bathy only"):
        _module().main()
