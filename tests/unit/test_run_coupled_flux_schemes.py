"""CLI + dispatch tests for the per-tile surface-flux schemes wired into
run_coupled: land=MOST, slab ocean=MOST, ocean air-sea=COARE.

Covers (1) the run_coupled argument parser flags + defaults and (2) the slab
ocean "most" dispatch added to SimpleOcean._ocean_turbulent_fluxes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "_run_coupled_mod", REPO / "scripts" / "run" / "run_coupled.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_flux_scheme_flag_defaults():
    """Defaults encode the user policy: land=MOST, slab=MOST, ocean air-sea
    scheme defaults 'constant' (set to coare3 at run time)."""
    args = mod.build_parser().parse_args([])
    assert args.land_bulk_scheme == "most"
    assert args.slab_bulk_scheme == "most"
    assert args.surface_bulk_scheme == "constant"


def test_flux_scheme_flags_roundtrip():
    """Each per-tile flag round-trips through the parser."""
    args = mod.build_parser().parse_args([
        "--land-bulk-scheme", "most",
        "--slab-bulk-scheme", "most",
        "--surface-bulk-scheme", "coare3",
    ])
    assert args.land_bulk_scheme == "most"
    assert args.slab_bulk_scheme == "most"
    assert args.surface_bulk_scheme == "coare3"


def test_surface_bulk_scheme_rejects_most():
    """'most' is NOT a valid air-sea scheme -- it must not parse.

    This test previously asserted the opposite ("'most' is now a valid choice
    for the air-sea/atm scheme too") and pinned a phantom. The history:
      2026-06-22 b5c423119  validate_strict starts REJECTING most
                            (_valid_surface_bulk = constant/coare3/large_yeager)
      2026-06-24 57979cdbf  most ADDED to these choices (this test came with it)
                            -> `--surface-bulk-scheme most` parsed, then died at
                            ModelDriver construction
      2026-07-03 e8bb82c53  review adds the flag's NOTE: "'most' is deliberately
                            NOT offered here ... the atmosphere surface layer's
                            compute_surface_fluxes treats 'most' as constant
                            (fixed-roughness LAND scheme), so offering it would
                            silently split the interface" -- but only wrote the
                            comment; the choices list stayed stale.
    The NOTE is the latest word and the code now matches it. Fixing this by
    WIDENING _valid_surface_bulk instead would be worse than the crash:
    turbulence/surface_layer.py gates the MOST path on ("coare3",
    "large_yeager") only, so an accepted "most" silently degrades to the
    constant-coefficient branch -- a loud crash traded for wrong physics.

    The LAND and SLAB tiles legitimately use MOST; that is covered by
    test_flux_scheme_flags_roundtrip via --land-bulk-scheme/--slab-bulk-scheme.
    """
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--surface-bulk-scheme", "most"])


@pytest.mark.parametrize("bad_flag", [
    "--land-bulk-scheme", "--slab-bulk-scheme", "--surface-bulk-scheme",
])
def test_flux_scheme_rejects_unknown(bad_flag):
    """argparse choices reject a typo'd scheme (dispatch hardening at the CLI)."""
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args([bad_flag, "garbage_scheme"])


def test_stomata_flag():
    """Stomatal conductance is DEFAULT ON for coupled runs; --no-stomata opts out."""
    assert mod.build_parser().parse_args([]).stomata is True
    assert mod.build_parser().parse_args(["--stomata"]).stomata is True
    assert mod.build_parser().parse_args(["--no-stomata"]).stomata is False


def test_coupling_diag_days_clamp():
    """diag_days is the atm-ocean coupling interval for the dynamic ocean; it is
    clamped to <=10 (the stale-SST overheating-instability guard), and left
    untouched for slab/two_layer or when already tight."""
    f = mod.clamp_coupling_diag_days
    assert f("dynamic", 20) == 10          # loose -> clamped
    assert f("dynamic", 30) == 10
    assert f("dynamic", 10) == 10          # at the cap -> unchanged
    assert f("dynamic", 5) == 5            # tight -> unchanged
    assert f("slab", 20) == 20             # slab ocean unaffected
    assert f("two_layer", 60) == 60
    assert f("fixed", 30) == 30


def test_slab_ocean_most_dispatch_finite():
    """SimpleOcean._ocean_turbulent_fluxes accepts scheme='most' and returns
    finite SH/LH (the slab=MOST path)."""
    import jax.numpy as jnp
    from legoesm.ocean.simple_ocean import (
        SimpleOceanConfig, _ocean_turbulent_fluxes,
    )
    from legoesm.thermo import saturation_mixing_ratio
    from legoesm.core.coupling_fields import AtmToSurface

    shape = (8, 16)
    z = jnp.zeros(shape)
    fc = AtmToSurface(
        sw_down=jnp.full(shape, 200.0), lw_down=jnp.full(shape, 350.0),
        precip_total=z, precip_snow=z,
        T_lowest=jnp.full(shape, 288.0), q_lowest=jnp.full(shape, 8e-3),
        u_lowest=jnp.full(shape, 4.0), v_lowest=z,
        p_lowest=jnp.full(shape, 1.0e5), p_surface=jnp.full(shape, 1.0e5),
        rho_lowest=jnp.full(shape, 1.15), cos_zenith=jnp.full(shape, 0.5),
        co2_ppmv=jnp.array(400.0), has_radiation=jnp.array(1.0),
        has_precipitation=jnp.array(0.0),
    )
    T_sfc = jnp.full(shape, 295.0)
    q_sfc = saturation_mixing_ratio(T_sfc, fc.p_surface)
    sh, lh = _ocean_turbulent_fluxes(
        T_sfc, q_sfc, fc, SimpleOceanConfig(bulk_scheme="most"))
    assert jnp.all(jnp.isfinite(sh)) and jnp.all(jnp.isfinite(lh))


def test_slab_ocean_unknown_scheme_raises():
    """Dispatch hardening: an unknown slab scheme still raises (not silent)."""
    import jax.numpy as jnp
    from legoesm.ocean.simple_ocean import (
        SimpleOceanConfig, _ocean_turbulent_fluxes,
    )
    from legoesm.core.coupling_fields import AtmToSurface

    shape = (4, 4)
    z = jnp.zeros(shape)
    fc = AtmToSurface(
        sw_down=z, lw_down=z, precip_total=z, precip_snow=z,
        T_lowest=jnp.full(shape, 288.0), q_lowest=jnp.full(shape, 8e-3),
        u_lowest=jnp.full(shape, 4.0), v_lowest=z,
        p_lowest=jnp.full(shape, 1.0e5), p_surface=jnp.full(shape, 1.0e5),
        rho_lowest=jnp.full(shape, 1.15), cos_zenith=jnp.full(shape, 0.5),
        co2_ppmv=jnp.array(400.0), has_radiation=jnp.array(0.0),
        has_precipitation=jnp.array(0.0),
    )
    with pytest.raises(ValueError, match="Unknown SimpleOceanConfig.bulk_scheme"):
        _ocean_turbulent_fluxes(
            jnp.full(shape, 295.0), jnp.full(shape, 1e-2), fc,
            SimpleOceanConfig(bulk_scheme="garbage"))


# ===========================================================================
# Land runoff scheme reachability
# ===========================================================================

def test_land_runoff_scheme_reaches_the_effective_slab_land_config():
    """--land-runoff-scheme topmodel must reach LandConfig.runoff_scheme.

    TOPMODEL is implemented in slab_land, param-spec'd as ``land.topmodel``, and
    dispatch-guarded -- but LandConfig was built with NO arguments, pinning
    runoff_scheme at "bucket". The scheme was unselectable from any driver.

    Resolved against the EFFECTIVE config (post-preset), which is the fix for
    the codex High: the override used to be gated on `if args.land_scheme is not
    None`, so `--land-runoff-scheme topmodel` ALONE, or with --preset
    slab_simple, was silently dropped.
    """
    from legoesm.driver.coupled_config import PRESETS

    assert mod.build_parser().parse_args([]).land_runoff_scheme is None
    out = mod.apply_land_runoff_scheme(PRESETS["slab_simple"](), "topmodel")
    assert out.land_config.runoff_scheme == "topmodel"


def test_land_runoff_unset_is_a_no_op():
    """A default run must stay byte-identical -- same object, not a rebuild.

    None (never asked) is the ONLY no-op. An EXPLICIT --land-runoff-scheme
    bucket is a request and must be honoured or refused, not ignored (codex).
    """
    from legoesm.driver.coupled_config import PRESETS

    cfg = PRESETS["slab_simple"]()
    assert mod.apply_land_runoff_scheme(cfg, None) is cfg


def test_land_runoff_scheme_rejects_multilayer_loudly():
    """MultiLayerLandConfig has NO runoff_scheme field (it resolves runoff
    through its Richards column), so the flag cannot be honoured. Reject rather
    than silently ignore -- the same failure as `--iwm` dropped under
    `--vertical-mixing-scheme catke`.

    Checked on the PRESET, not on --land-scheme: --preset full_coupled is
    multilayer without anyone naming a land scheme, and that path used to be
    missed entirely.
    """
    from legoesm.driver.coupled_config import PRESETS

    with pytest.raises(SystemExit, match="SLAB"):
        mod.apply_land_runoff_scheme(PRESETS["full_coupled"](), "topmodel")


def test_land_runoff_scheme_rejects_a_landless_config():
    """aquaplanet has f_land_mode='zero' -> the driver builds f_land = 0
    everywhere, so no land runs and runoff is inert."""
    from legoesm.driver.coupled_config import PRESETS

    with pytest.raises(SystemExit, match="NO land area"):
        mod.apply_land_runoff_scheme(PRESETS["aquaplanet"](), "topmodel")


def test_land_runoff_rejects_zero_land_fraction_even_with_a_slab_land_model():
    """THE case a land_mode check misses (codex HIGH).

    `--preset aquaplanet --land-scheme slab` sets land_mode='slab' and a real
    LandConfig, but f_land_mode stays 'zero', so the driver gives the land tile
    ZERO area and runoff is silently inert. The LAND FRACTION decides, not the
    land model.
    """
    from legoesm.driver.coupled_config import PRESETS

    cfg = PRESETS["aquaplanet"](**mod.land_scheme_overrides("slab"))
    assert cfg.land_mode == "slab"          # a land MODEL is configured...
    assert cfg.f_land_mode == "zero"        # ...with no land AREA
    with pytest.raises(SystemExit, match="NO land area"):
        mod.apply_land_runoff_scheme(cfg, "topmodel")


def test_land_runoff_rejects_landless_via_land_mode_none():
    """The OTHER way to have no land area (codex): with f_land_mode='analytical'
    the driver generates its analytical mask only when land_mode != "none", so
    land_mode='none' yields f_land = 0 too. Not reachable from the current CLI,
    but this helper takes any CoupledConfig and must not accept-then-ignore one.
    Both fields are needed -- each caught a case the other missed.
    """
    from legoesm.driver.coupled_config import PRESETS

    cfg = PRESETS["slab_simple"]()._replace(land_mode="none")
    assert cfg.f_land_mode == "analytical"     # not the 'zero' case
    with pytest.raises(SystemExit, match="NO land area"):
        mod.apply_land_runoff_scheme(cfg, "topmodel")


def test_land_runoff_help_does_not_overclaim():
    """The help said "Requires --land-scheme slab", which is false: slab presets
    and --ocean woa's implicit slab work too. (My first attempt at this fix used
    a regex that silently did not match -- codex caught that it never landed.)
    """
    action = next(a for a in mod.build_parser()._actions
                  if a.dest == "land_runoff_scheme")
    assert "Requires --land-scheme slab" not in action.help
    assert "SLAB" in action.help.upper()


def test_explicit_bucket_is_refused_where_runoff_cannot_apply():
    """An explicit request must be honoured or refused, never ignored (codex).

    Comparing against LandConfig's default would silently accept
    `--land-runoff-scheme bucket` on a config that cannot honour runoff at all.
    """
    from legoesm.driver.coupled_config import PRESETS

    with pytest.raises(SystemExit, match="NO land area"):
        mod.apply_land_runoff_scheme(PRESETS["aquaplanet"](), "bucket")
    with pytest.raises(SystemExit, match="SLAB"):
        mod.apply_land_runoff_scheme(PRESETS["full_coupled"](), "bucket")


def test_land_runoff_multilayer_ok_when_unset():
    """multilayer with the flag UNSET must NOT raise (nothing was requested)."""
    from legoesm.driver.coupled_config import PRESETS

    cfg = PRESETS["full_coupled"]()
    assert mod.apply_land_runoff_scheme(cfg, None) is cfg


def test_main_really_applies_land_runoff_to_the_driver_config(monkeypatch):
    """PRODUCTION reachability, not the helper (the earlier tests pinned only
    land_scheme_overrides and so missed the codex High entirely).

    This is the exact command that was silently ignored: topmodel with NO
    --land-scheme.
    """
    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured["args"] = a
        captured.update(kw)
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    monkeypatch.setattr(sys, "argv", [
        "run_coupled", "--preset", "slab_simple",
        "--land-runoff-scheme", "topmodel", "--days", "1"])

    with pytest.raises(_StopError):
        mod.main()

    coupled_cfg = captured["args"][1]
    assert coupled_cfg.land_config.runoff_scheme == "topmodel", (
        "--land-runoff-scheme topmodel was dropped before the driver"
    )


@pytest.mark.parametrize("argv,want", [
    ([], False),
    (["--couple-surface-fluxes"], True),
])
def test_couple_surface_fluxes_reaches_the_driver_config(monkeypatch, argv, want):
    """--couple-surface-fluxes reaches the CoupledConfig the driver gets, on
    the default (slab) ocean too; unset keeps the library default off."""
    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured["args"] = a
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    monkeypatch.setattr(sys, "argv", ["run_coupled", "--days", "1"] + argv)
    with pytest.raises(_StopError):
        mod.main()
    assert captured["args"][1].couple_surface_fluxes is want


_SLAB, _WOA = ["--preset", "slab_simple"], ["--ocean", "dynamic", "--ocean-ic", "woa"]
_ON = ["--couple-surface-radiation"]


@pytest.mark.parametrize("argv,want", [
    (_SLAB, False),                             # not asked for: unstable there
    (_SLAB + _ON, True),
    (["--preset", "slab_richards"] + _ON, True),
    (_SLAB + ["--no-couple-surface-radiation"], False),
    (_WOA, True),
    (_WOA + ["--no-couple-surface-radiation"], False),
    (_WOA + ["--dynamic-albedo"], False),
    (_WOA + ["--atm-owns-surface"], False),
    (_ON, False),                               # aquaplanet: the coupler steps no land
    (["--preset", "slab_richards", "--atm-owns-surface"] + _ON, False),
    (_SLAB + _ON + ["--grid", "gaussian"], False),    # its atmosphere never reads the coupler's surface
    (_SLAB + _ON + ["--grid", "voronoi"], False),
    (_SLAB + _ON + ["--dynamic-albedo"], False),      # the radiation refuses the two together
])
def test_couple_surface_radiation_reaches_the_driver_config(monkeypatch, argv, want):
    """--couple-surface-radiation, asked for, reaches the driver wherever the coupler
    steps the land; not given, only a WOA ocean start switches it on."""
    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured["args"] = a
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    monkeypatch.setattr(sys, "argv", ["run_coupled", "--days", "1"] + argv)
    with pytest.raises(_StopError):
        mod.main()
    assert captured["args"][1].couple_surface_radiation is want


@pytest.mark.parametrize("argv,want", [
    ([], False),
    (["--atm-owns-surface"], True),
])
def test_atm_owns_surface_reaches_the_driver_config(monkeypatch, argv, want):
    """--atm-owns-surface reaches the CoupledConfig the driver gets; unset
    keeps the library default off."""
    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured["args"] = a
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    monkeypatch.setattr(sys, "argv", ["run_coupled", "--days", "1"] + argv)
    with pytest.raises(_StopError):
        mod.main()
    assert captured["args"][1].atm_owns_surface is want


def test_land_runoff_cli_rejects_unknown():
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--land-runoff-scheme", "garbage"])


# ===========================================================================
# Sea ice: the whole component had NO cli surface
# ===========================================================================

def test_sea_ice_default_is_none_so_a_default_run_is_unchanged():
    assert mod.build_sea_ice_config(mod.build_parser().parse_args([])) is None


@pytest.mark.parametrize("flag,sub,extra", [
    ("--ice-snow", "snow", []),
    ("--ice-brine", "brine", []),
    # ridging is inert without multi-category ice + a dynamics mode, and the
    # builder now REFUSES that combination -- so ask for a runnable one.
    ("--ice-ponds", "ponds", []),
])
def test_sea_ice_sub_models_are_selectable(flag, sub, extra):
    """Each sub-model is gated by a ``bool = False``.

    Bools are NOT ``:float``-spec-eligible, so ``--params`` can never reach
    them, and run_coupled built ``SeaIceConfig()`` with no arguments and had no
    ``--ice*`` flag at all -- so snow, brine and melt ponds were every one of
    them impossible to switch on from any driver.

    RIDGING is deliberately absent HERE: it needs multi-category ice, which
    this driver's scalar-slab coupler tile cannot carry (run_omip_core2
    reaches it via --ice-categories/--ice-ridging), so it gets a rejection
    test below instead of an offer.
    """
    cfg = mod.build_sea_ice_config(mod.build_parser().parse_args([flag] + extra))
    assert getattr(cfg, sub).enabled is True


def test_enabling_a_sub_model_preserves_its_other_tuned_fields():
    """`_replace(enabled=True)` must not clobber the calibrated defaults."""
    from legoesm.ice.config import SeaIceConfig

    cfg = mod.build_sea_ice_config(mod.build_parser().parse_args(["--ice-snow"]))
    assert cfg.snow._replace(enabled=False) == SeaIceConfig().snow


@pytest.mark.parametrize("flag,field,value,extra", [
    ("--ice-shortwave-scheme", "shortwave_scheme", "delta_eddington", []),
    # each of these is INERT without its companion, and the builder refuses the
    # inert form -- so pass the combination that actually runs.
    ("--ice-bulk-scheme", "bulk_scheme", "most", []),
    ("--ice-stability-scheme", "stability_scheme", "grachev2007_sheba",
     ["--ice-bulk-scheme", "most"]),
])
def test_sea_ice_scheme_fields_are_selectable(flag, field, value, extra):
    """`str` fields -- also unreachable via --params (:float-only)."""
    cfg = mod.build_sea_ice_config(
        mod.build_parser().parse_args([flag, value] + extra))
    assert getattr(cfg, field) == value


@pytest.mark.parametrize("flag", [
    "--ice-shortwave-scheme", "--ice-bulk-scheme",
    "--ice-stability-scheme",
])
def test_sea_ice_scheme_flags_reject_unknown(flag):
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args([flag, "garbage_scheme"])


def test_cli_sea_ice_config_survives_the_params_layer():
    """THE load-bearing pin: assert what main() actually threads.

    apply_coupled_params REBUILDS the bundle and returns its ice config, so a
    CLI-built one had to be seeded INTO it -- otherwise --ice-ridging was
    silently discarded the moment --params was also passed.

    This also shows the gap precisely: ``ice.ridging.e_star`` was ALWAYS
    tunable via --params, while ``ridging.enabled`` is a bool that --params can
    never reach. You could tune ridging's coefficients but never turn ridging
    on.
    """
    import json
    import tempfile
    from pathlib import Path

    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.coupled_config import CoupledConfig

    ice = mod.build_sea_ice_config(mod.build_parser().parse_args(["--ice-snow"]))
    p = Path(tempfile.mkdtemp()) / "params.json"
    p.write_text(json.dumps({"ice.ridging.e_star": 0.5}))
    out = mod.apply_coupled_params(str(p), "analytical", ExperimentConfig(),
                                   CoupledConfig(), None, ice)
    ice_out = out[3]
    assert ice_out.snow.enabled is True, "--ice-snow lost to --params"
    assert ice_out.ridging.e_star == 0.5, "--params did not apply"


def test_main_actually_threads_the_cli_sea_ice_config():
    """main() must BUILD the ice config from args, not pass None.

    Every test above exercises build_sea_ice_config / apply_coupled_params.
    Reverting main()'s `ice_config = build_sea_ice_config(args)` back to
    `ice_config = None` leaves them ALL green -- the flags would parse, the
    helpers would work, and the driver would still get None. That is exactly
    how `--ddm` shipped inert (codex), so pin the call site itself.

    AST rather than a full main() run: main() builds grids and a driver, which
    a unit test cannot afford, but the wiring is a static fact.
    """
    import ast
    from pathlib import Path

    src = Path("scripts/run/run_coupled.py").read_text()
    tree = ast.parse(src)
    main_fn = next(n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = {
        n.func.id for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "build_sea_ice_config" in calls, (
        "main() never calls build_sea_ice_config -- every --ice-* flag would "
        "parse and be silently dropped before reaching CoupledESMDriver"
    )
    # ...and the RESULT must be what the driver receives. Checking only that
    # the kwarg EXISTS is tautological: `ice_config = None` followed by
    # `CoupledESMDriver(..., ice_config=None)` satisfies it while dropping
    # every flag -- exactly the regression this test claims to catch (codex).
    # So follow the dataflow: name assigned from the builder == name passed.
    built = {
        t.id for n in ast.walk(main_fn)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
        and n.value.func.id == "build_sea_ice_config"
        for t in n.targets if isinstance(t, ast.Name)
    }
    assert built, "build_sea_ice_config() result is never assigned"

    driver_call = next(
        n for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == "CoupledESMDriver"
    )
    passed = {k.arg: k.value for k in driver_call.keywords}
    assert "ice_config" in passed, "CoupledESMDriver is not given ice_config"
    val = passed["ice_config"]
    assert isinstance(val, ast.Name) and val.id in built, (
        f"CoupledESMDriver(ice_config=...) is not the build_sea_ice_config "
        f"result (got {ast.dump(val)}); every --ice-* flag would be dropped"
    )


# --- no --ice-* flag may be silently INERT ---------------------------------
#
# Enabling a sub-model is not the same as reaching it. Codex found --ice-ridging
# and --ice-itd-remap still did NOTHING at the defaults -- i.e. the sea-ice fix
# had reproduced the --ddm mistake it was written to fix. These pin the guards.

def test_there_is_no_ridging_flag():
    """Ridging needs multi-category ice AND an ice velocity.

    run_coupled builds a scalar-slab SeaIceState (init_surface_state), and
    step_sea_ice RAISES for n_categories>1 without a DynamicSeaIceState — so
    ridging stays unreachable from THIS driver and the flag stays absent.
    (run_omip_core2 now reaches it: --ice-categories/--ice-ridging build the
    multi-category DynamicSeaIceState there; wiring the COUPLED tile onto a
    dynamic state is a separate feature.)

    An earlier draft added --ice-categories/--ice-dynamics to "reach" it; those
    were PHANTOMS that crashed on the first step. A later draft kept
    --ice-ridging as an always-exiting flag, then hid it with argparse.SUPPRESS
    -- but a flag that can only ever exit is still a phantom, and since it never
    shipped there is no compatibility to preserve (codex). It is simply gone.
    """
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--ice-ridging"])


def test_ice_categories_now_reachable_dynamics_still_gated():
    """2026-07-22: --ice-categories is now REAL — the coupled tile runs
    multi-category ITD thermodynamics (build_sea_ice_config sets n_categories,
    init_surface_state builds a DynamicSeaIceState).  --ice-dynamics stays a
    phantom: EVP/mEVP + free-drift need the ice-velocity / grid-global momentum
    solve that the per-cell coupled tile does not provide (run_omip_core2 only).
    """
    # --ice-categories parses and builds a multi-category config.
    args = mod.build_parser().parse_args(["--ice-categories", "5"])
    assert args.ice_categories == 5
    cfg = mod.build_sea_ice_config(args)
    assert cfg is not None and cfg.n_categories == 5
    assert cfg.dynamics == "none"  # thermodynamics only in the coupled tile
    # A non-positive category count is rejected loudly.
    with pytest.raises(SystemExit):
        mod.build_sea_ice_config(
            mod.build_parser().parse_args(["--ice-categories", "0"]))
    # --ice-dynamics remains absent (unreachable velocity solve).
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--ice-dynamics", "evp"])


def test_there_is_no_itd_remap_flag():
    """itd_remap has exactly two values: 'simple' (the default) and
    'lipscomb2001' (which dispatches only inside the multi-category branch
    this driver's slab tile cannot reach; run_omip_core2 sets it there
    automatically with --ice-categories >= 2). A flag whose sole accepted
    value HERE is the default is decoration, so it is deliberately absent.
    """
    for phantom in ("--ice-itd-remap",):
        with pytest.raises(SystemExit):
            mod.build_parser().parse_args([phantom, "simple"])


def test_ice_stability_scheme_rejects_the_constant_bulk_branch():
    """The constant branch uses simple_bulk_fluxes and never reads stability."""
    with pytest.raises(SystemExit, match="only read by the MOST bulk branch"):
        mod.build_sea_ice_config(mod.build_parser().parse_args(
            ["--ice-stability-scheme", "grachev2007_sheba"]))
    cfg = mod.build_sea_ice_config(mod.build_parser().parse_args(
        ["--ice-stability-scheme", "grachev2007_sheba",
         "--ice-bulk-scheme", "most"]))
    assert cfg.stability_scheme == "grachev2007_sheba"


@pytest.mark.parametrize("scheme", ["constant", "most", "coare3", "large_yeager"])
def test_ice_bulk_offers_every_scheme_the_dispatch_accepts(scheme):
    """sea_ice._bulk_flux_dispatch accepts all four; the CLI offered only two
    (codex). Note 'most' is GENUINE MOST here (ice roughness), unlike the
    atmosphere where it silently degrades to constant -- which is why
    VALID_SURFACE_BULK omits it but this list keeps it.
    """
    args = ["--ice-bulk-scheme", scheme]
    if scheme != "constant":
        pass  # no cross-field contract on the ice tile
    cfg = mod.build_sea_ice_config(mod.build_parser().parse_args(args))
    if scheme == "constant":
        assert cfg is None      # == the default, nothing requested
    else:
        assert cfg.bulk_scheme == scheme


def test_main_really_passes_the_cli_ice_config_to_the_driver(monkeypatch):
    """EXECUTION-level pin: run main() and capture what the driver receives.

    The AST test above proves the name assigned from build_sea_ice_config is
    the name passed as ice_config=. That is NOT sufficient (codex): main()
    REBINDS ice_config through apply_coupled_params when --params is given, so
    a refactor that reassigns or sanitizes it to None in between still matches
    by name. Only running the thing settles it.

    CoupledESMDriver is imported inside main(), so patch it at its source
    module. The recorder raises immediately -- we want the constructor
    ARGUMENTS, not a driver (which would build grids and cost far more than a
    unit test can afford).
    """
    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured.update(kw)
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    monkeypatch.setattr(sys, "argv", ["run_coupled", "--ice-snow", "--days", "1"])

    with pytest.raises(_StopError):
        mod.main()

    ice = captured.get("ice_config")
    assert ice is not None, (
        "main() passed ice_config=None despite --ice-snow -- the flag parsed "
        "and was dropped before the driver"
    )
    assert ice.snow.enabled is True, "--ice-snow did not survive to the driver"


def test_main_ice_config_survives_the_params_rebinding(monkeypatch, tmp_path):
    """The specific hole the AST test cannot see (codex): --params REBINDS
    ice_config via apply_coupled_params. A rebinding that dropped the CLI
    config would keep the same variable name and pass the AST check.
    """
    import json

    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured.update(kw)
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    pf = tmp_path / "params.json"
    pf.write_text(json.dumps({"ice.ridging.e_star": 0.5}))
    monkeypatch.setattr(sys, "argv", ["run_coupled", "--ice-snow",
                                      "--params", str(pf), "--days", "1"])

    with pytest.raises(_StopError):
        mod.main()

    ice = captured["ice_config"]
    assert ice.snow.enabled is True, "--ice-snow lost to the --params rebinding"
    assert ice.ridging.e_star == 0.5, "--params did not apply"


_LY_FLAGS = ["--surface-bulk-scheme", "large_yeager",
             "--surface-large-yeager-neutral-width", "0",
             "--surface-large-yeager-dthv-width", "0.02",
             "--surface-large-yeager-cd-cutoff-width", "0.25"]


def test_large_yeager_width_defaults_match_both_configs():
    """Unset width flags (#2241) equal the ExperimentConfig AND CouplerConfig
    defaults, so a default run is bit-identical on both sides."""
    from legoesm.coupler.config import CouplerConfig
    from legoesm.driver.config import ExperimentConfig
    args = mod.build_parser().parse_args([])
    for f in ("neutral", "dthv", "cd_cutoff"):
        v = getattr(args, f"surface_large_yeager_{f}_width")
        assert v == getattr(ExperimentConfig(), f"surface_large_yeager_{f}_width")
        assert v == getattr(CouplerConfig(), f"large_yeager_{f}_width")


def test_surface_flux_widths_reach_the_coupler_ocean_tile():
    """The widths reach the coupler ocean tile config main() hands the driver."""
    cpl = mod.build_coupler_config(mod.build_parser().parse_args(_LY_FLAGS))
    assert cpl.bulk_scheme == "large_yeager"
    assert cpl.large_yeager_neutral_width == 0.0
    assert cpl.large_yeager_dthv_width == 0.02
    assert cpl.large_yeager_cd_cutoff_width == 0.25


def test_main_really_passes_surface_flux_widths_to_both_sides(monkeypatch):
    """PRODUCTION reachability: main() hands the driver an atmosphere config
    and a coupler config both carrying the CLI widths (no air-sea split)."""
    import legoesm.driver.coupled_esm_driver as ced

    captured = {}

    class _StopError(Exception):
        pass

    def _recorder(*a, **kw):
        captured["args"] = a
        captured.update(kw)
        raise _StopError

    monkeypatch.setattr(ced, "CoupledESMDriver", _recorder)
    monkeypatch.setattr(sys, "argv", ["run_coupled", "--days", "1"] + _LY_FLAGS)
    with pytest.raises(_StopError):
        mod.main()
    atm = captured["args"][0]
    cpl = captured["coupler_config"]
    assert (atm.surface_large_yeager_neutral_width,
            atm.surface_large_yeager_dthv_width,
            atm.surface_large_yeager_cd_cutoff_width) == (0.0, 0.02, 0.25)
    assert (cpl.large_yeager_neutral_width, cpl.large_yeager_dthv_width,
            cpl.large_yeager_cd_cutoff_width) == (0.0, 0.02, 0.25)


# ---------------------------------------------------------------------------
# Two-layer slab soil (--land-two-layer-soil)
# ---------------------------------------------------------------------------

def test_land_two_layer_soil_flag_roundtrip():
    """--land-two-layer-soil / --no-land-two-layer-soil reach
    LandConfig.two_layer_soil on the effective slab land config; unset is the
    only no-op."""
    from legoesm.driver.coupled_config import PRESETS
    parser = mod.build_parser()
    assert parser.parse_args([]).land_two_layer_soil is None
    on = parser.parse_args(["--land-two-layer-soil"]).land_two_layer_soil
    off = parser.parse_args(["--no-land-two-layer-soil"]).land_two_layer_soil
    assert on is True and off is False
    cfg = PRESETS["slab_simple"]()
    assert cfg.land_config.two_layer_soil is False
    assert mod.apply_land_two_layer_soil(cfg, None) is cfg
    out = mod.apply_land_two_layer_soil(cfg, on)
    assert out.land_config.two_layer_soil is True
    assert out.land_config._replace(two_layer_soil=False) == cfg.land_config
    assert mod.apply_land_two_layer_soil(out, off).land_config.two_layer_soil is False


@pytest.mark.parametrize("value", [True, False])
def test_land_two_layer_soil_refused_where_it_cannot_apply(value):
    from legoesm.driver.coupled_config import PRESETS
    with pytest.raises(SystemExit, match="SLAB"):
        mod.apply_land_two_layer_soil(PRESETS["full_coupled"](), value)
    with pytest.raises(SystemExit, match="NO land area"):
        mod.apply_land_two_layer_soil(PRESETS["aquaplanet"](), value)


def test_land_two_layer_soil_refused_when_atmosphere_owns_surface():
    from legoesm.driver.coupled_config import PRESETS
    cfg = PRESETS["slab_simple"]()._replace(atm_owns_surface=True)
    with pytest.raises(SystemExit, match="atm_owns_surface"):
        mod.apply_land_two_layer_soil(cfg, True)
