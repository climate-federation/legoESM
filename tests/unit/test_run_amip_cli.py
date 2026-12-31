"""CLI coverage for the real AMIP entrypoint."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import jax
import pytest

from legoesm import constants
from scripts.run.run_amip import (
    _ARGV_DISTRIBUTED_MODE_DEFAULT,
    _apply_aimip_classical_overrides,
    _apply_spectral_scheme_fallback,
    _argv_distributed_flag,
    _argv_distributed_mode,
    _argv_federates,
    _postprocess_args,
    _print_forcing_activity,
    _require_full_physics_for_amip,
    build_arg_parser,
    build_config_from_args,
)

jax.config.update("jax_enable_x64", True)


def test_icon_turbulence_selector():
    from legoesm.atmosphere.physics.turbulence.icon_turb import icon_turb_turbulence
    from legoesm.atmosphere.physics.turbulence.integration import get_turbulence_fn
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    argv = ["--dataset", "analytical", "--turbulence", "icon_turb"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(argv), parser))
    cfg.validate_strict()
    turbulence = turbulence_config_for(cfg)
    name, kernel, _ = get_turbulence_fn(turbulence)
    assert name == cfg.turbulence == "icon_turb"
    assert kernel is icon_turb_turbulence
    with pytest.raises(ValueError, match="Unknown turbulence scheme"):
        get_turbulence_fn(turbulence._replace(scheme="icon_typo"))


def test_spectral_scheme_fallback():
    p = build_arg_parser()
    base = ["--grid-type", "gaussian", "--discretization", "spectral",
            "--truncation", "21"]

    # Default (prognostic tiedtke/mcfarlane) on spectral -> auto diagnostic.
    a = _apply_spectral_scheme_fallback(p.parse_args(base), base)
    assert a.convection == "sbm", "spectral did not fall back to diagnostic convection"
    assert "mcfarlane" not in str(a.gravity_wave_drag), \
        "spectral did not fall back off prognostic GWD"
    assert a.gravity_wave_drag == "rayleigh"

    # Explicit --convection is honoured verbatim (user's call, even if prognostic).
    argv = base + ["--convection", "tiedtke"]
    a2 = _apply_spectral_scheme_fallback(p.parse_args(argv), argv)
    assert a2.convection == "tiedtke", "explicit --convection was overridden"

    # Non-spectral grid: no-op (keeps the prognostic defaults).
    cs = ["--grid-type", "cubed_sphere", "--discretization", "cdgrid"]
    a3 = _apply_spectral_scheme_fallback(p.parse_args(cs), cs)
    assert a3.convection == "tiedtke", "non-spectral grid wrongly swapped schemes"


def test_seifert_beheng_variant_round_trip(tmp_path):
    from legoesm.driver.model_driver import _spectral_micro_config
    from legoesm.driver.physics_pipeline import _resolve_microphysics

    parser = build_arg_parser()
    argv = ["--dataset", "analytical", "--microphysics", "seifert_beheng"]
    from legoesm.driver.run_config_yaml import load_yaml_config

    for options, variant, enabled in (
        ([], "gsam_m2005", False),
        (["--seifert-beheng-variant", "icon_2mom"], "icon_2mom", False),
        (["--seifert-beheng-variant", "icon_2mom", "--icon-2mom-lprogmelt",
          "--icon-2mom-luse-mu-dm-rain"], "icon_2mom", True),
    ):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args(argv + options), parser))
        assert cfg.seifert_beheng_variant == variant
        cfg.validate_strict()
        for leaf in (_spectral_micro_config(cfg).seifert_beheng, _resolve_microphysics(cfg)[1]):
            assert leaf.variant == variant
            assert leaf.icon_2mom_lprogmelt is enabled
            assert leaf.icon_2mom_luse_mu_Dm_rain is enabled

    deck = Path(__file__).resolve().parents[2] / "config/amip/amip_icon_2mom_lwf.yaml"
    override = tmp_path / deck.name
    override.write_text(deck.read_text() + "\nicon_2mom_lwf_bound_width_rel: 0.0\n")
    parser.set_defaults(**load_yaml_config(override, parser))
    args = parser.parse_args(["--config", str(override)])
    cfg = build_config_from_args(_postprocess_args(args, parser))
    cfg.validate_strict()
    assert cfg.icon_2mom_lprogmelt and cfg.icon_2mom_luse_mu_Dm_rain
    for leaf in (_spectral_micro_config(cfg).seifert_beheng, _resolve_microphysics(cfg)[1]):
        assert leaf.icon_2mom_lwf_bound_width_rel == 0.0


@pytest.mark.parametrize("scheme", ("kessler", "none"))
def test_amip_seifert_beheng_variant_requires_matching_scheme(scheme):
    parser = build_arg_parser()
    argv = ["--dataset", "analytical", "--microphysics", scheme,
            "--seifert-beheng-variant", "icon_2mom"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(argv), parser))
    with pytest.raises(ValueError, match="requires microphysics='seifert_beheng'"):
        cfg.validate_strict()


def test_multilayer_land_flags_flow_to_config():
    parser = build_arg_parser()
    # default: slab land (multilayer off)
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.use_multilayer_land is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--land-mask-file", "lsm.nc",
        "--use-multilayer-land",
        "--multilayer-n-layers", "8",
        "--multilayer-soil-depth", "4.5",
    ]), parser))
    assert cfg_on.use_multilayer_land is True
    assert cfg_on.multilayer_n_layers == 8
    assert cfg_on.multilayer_soil_depth == 4.5


def test_land_update_seconds_flows_to_config_and_validates():
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.land_update_seconds == 0.0

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--land-mask-file", "lsm.nc",
        "--use-multilayer-land",
        "--land-update-seconds", "300",
    ]), parser))
    assert cfg_on.land_update_seconds == 300.0

    # A cadence without the multilayer land is a silently-inert knob and
    # must be refused by validate_strict.
    import pytest
    cfg_bad = cfg_off._replace(land_update_seconds=300.0)
    with pytest.raises(ValueError, match="land_update_seconds"):
        cfg_bad.validate_strict()
    with pytest.raises(ValueError, match="land_update_seconds"):
        cfg_on._replace(land_update_seconds=-1.0).validate_strict()


def test_hard_saturation_adjustment_flag_flows_to_config():
    """--hard-saturation-adjustment round-trips to ExperimentConfig (opt-in
    warm-rain hard saturation-adjustment guard; default OFF)."""
    parser = build_arg_parser()
    # default OFF: byte-identical smooth microphysics path
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.hard_saturation_adjustment is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--hard-saturation-adjustment",
    ]), parser))
    assert cfg_on.hard_saturation_adjustment is True

    # BooleanOptionalAction exposes the explicit --no- off switch.
    cfg_no = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--no-hard-saturation-adjustment",
    ]), parser))
    assert cfg_no.hard_saturation_adjustment is False


def test_use_clubb_cloud_fraction_flag_flows_to_config():
    """--use-clubb-cloud-fraction round-trips to ExperimentConfig (marine-Sc
    albedo lever; radiation then reads diagnostic CLUBB's PDF cloud fraction)."""
    parser = build_arg_parser()
    # default OFF: RH grid-scale cloud fraction (byte-identical path)
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.use_clubb_cloud_fraction is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "clubb",
        "--use-clubb-cloud-fraction",
    ]), parser))
    assert cfg_on.use_clubb_cloud_fraction is True
    # explicit negation restores the default (BooleanOptionalAction)
    cfg_neg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--no-use-clubb-cloud-fraction",
    ]), parser))
    assert cfg_neg.use_clubb_cloud_fraction is False


def test_clubb_prognostic_flag_reaches_the_turbulence_kernel():
    """--clubb-prognostic must round-trip AND reach the nested scheme config.

    The round-trip alone is not enough: ``turbulence_config_for`` is the single
    source every dycore's kernel is built from, so a flag that reaches
    ``ExperimentConfig`` but not that function is inert on every backend while
    reporting success. Both halves are asserted here.
    """
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.clubb_prognostic is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "clubb",
        "--clubb-prognostic",
    ]), parser))
    assert cfg_on.clubb_prognostic is True
    # the half that actually decides what runs
    assert turbulence_config_for(cfg_on).clubb.prognostic is True
    # and the diagnostic default really is the other value, so the assertion
    # above cannot pass by the field simply defaulting True.  Without the flag
    # the nested sub-config is left as None and dispatch substitutes a fresh
    # CLUBBConfig(), so ask what dispatch will actually run rather than reading
    # a slot that is legitimately empty.
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )
    cfg_diag = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "clubb",
    ]), parser))
    diag_tc = materialize_sub_config(turbulence_config_for(cfg_diag))
    assert diag_tc.clubb.prognostic is False


def test_clubb_prognostic_under_another_closure_is_refused():
    """Prognostic moments are a CLUBB feature; asking for them under Louis is a
    configuration error, not something to ignore quietly."""
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "louis",
        "--clubb-prognostic",
    ]), parser))
    with pytest.raises(ValueError, match="requires turbulence='clubb'"):
        turbulence_config_for(cfg)


def test_clubb_prognostic_not_swallowed_by_a_turbulence_override():
    """An explicit turbulence override is authoritative, but it must not make
    the prognostic request vanish.

    Found by review: the threading sat inside the no-override branch, so a run
    setting BOTH an override and clubb_prognostic resolved to the DIAGNOSTIC
    closure while reporting nothing -- the inert-knob failure this repo keeps
    hitting. Refusing is correct; silently honouring the flag would instead
    rewrite an object the caller declared authoritative.
    """
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import turbulence_config_for

    base = ExperimentConfig(turbulence="clubb", clubb_prognostic=True)
    diagnostic_override = base._replace(
        turbulence_override=TurbulenceConfig(scheme="clubb"))
    with pytest.raises(ValueError, match="turbulence_override"):
        turbulence_config_for(diagnostic_override)

    # an override that DOES select it resolves normally
    ok = base._replace(turbulence_override=TurbulenceConfig(
        scheme="clubb", clubb=CLUBBConfig(prognostic=True)))
    assert turbulence_config_for(ok).clubb.prognostic is True
    # and an override with the flag OFF is untouched (no false positive)
    off = ExperimentConfig(turbulence="clubb", clubb_prognostic=False)._replace(
        turbulence_override=TurbulenceConfig(scheme="clubb"))
    assert turbulence_config_for(off).scheme == "clubb"


def test_convective_precip_efficiency_cli_wiring_929():
    """#929: the shared --convective-precip-efficiency knob reaches the config
    for BOTH Tiedtke and Bechtold; UNSET is the ``None`` sentinel (each scheme
    keeps its own default) — never a silent 0.0 that would disable Bechtold's
    ON-by-default rain split."""
    parser = build_arg_parser()

    # Unset -> None sentinel (NOT 0.0): Bechtold keeps its own 0.7 default.
    cfg_unset = build_config_from_args(_postprocess_args(
        parser.parse_args(
            ["--dataset", "analytical", "--convection", "bechtold"]),
        parser))
    assert cfg_unset.convective_precip_efficiency is None

    # Bechtold + explicit PE now ALLOWED (the guard was Tiedtke-only) and
    # reaches the config.
    cfg_bech = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--convective-precip-efficiency", "0.7",
    ]), parser))
    assert cfg_bech.convective_precip_efficiency == 0.7

    # Explicit 0.0 for Bechtold (legacy no-split) is accepted and threaded.
    cfg_bech0 = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--convective-precip-efficiency", "0.0",
    ]), parser))
    assert cfg_bech0.convective_precip_efficiency == 0.0

    # Tiedtke (WRF port) closes its own precipitation: the knob is refused
    # (it would be silently inert), vote V14.
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--convection", "tiedtke",
            "--convective-precip-efficiency", "0.5",
        ]), parser)


def test_convective_precip_efficiency_rejected_for_non_massflux_929():
    """#929: --convective-precip-efficiency>0 requires a mass-flux scheme
    (tiedtke or bechtold); other schemes ignore the knob, so the run-guard
    rejects it rather than silently no-op.  (0.0 / unset are fine everywhere.)"""
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--convection", "sbm",
            "--convective-precip-efficiency", "0.7",
        ]), parser)


def test_no_use_multilayer_land_overrides_yaml_default():
    """--no-use-multilayer-land flips a set_defaults(True) (i.e. a --config YAML
    that enables the multilayer land) back off — needed to run a production
    YAML on the MPAS/spectral standalone backends (#869 MPAS probe)."""
    parser = build_arg_parser()
    parser.set_defaults(use_multilayer_land=True)  # what a YAML would do
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-use-multilayer-land",
    ]), parser))
    assert cfg.use_multilayer_land is False


def test_no_sponge_overrides_yaml_default():
    """--no-sponge flips a set_defaults(True) (a --config YAML enabling the
    #836 top sponge) back off — needed for the #847 drift-lever walk's
    sponge-off leg against amip_production.yaml."""
    parser = build_arg_parser()
    parser.set_defaults(sponge_enabled=True)  # what a YAML would do
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-sponge",
    ]), parser))
    assert cfg.sponge_enabled is False


def test_no_surface_tiled_overrides_yaml_default():
    """--no-surface-tiled flips a set_defaults(True) (a --config YAML enabling
    the tiled mosaic surface) back off — same MPAS/spectral escape hatch as
    --no-use-multilayer-land (the standalone backends don't run the tiled
    coupled pipeline; validate_strict otherwise demands an active land tile)."""
    parser = build_arg_parser()
    parser.set_defaults(surface_tiled=True)  # what a YAML would do
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-surface-tiled",
    ]), parser))
    assert cfg.surface_tiled is False


def test_multilayer_land_accepted_on_mpas():
    """use_multilayer_land + MPAS grid parses (MPAS port,
    tasks/mpas_land_port.md): the tile is stepped in the MPAS driver loop with
    skin-T feedback via forcing['T_sfc'].  The old early argparse rejection
    (VoronoiMesh had no lat/lat2d) is retired — setup now reads latCell."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-mask-file", "land_mask.nc",
        "--grid-type", "mpas", "--discretization", "mpas",
        "--use-multilayer-land",
    ]), parser)
    cfg = build_config_from_args(args)
    assert cfg.use_multilayer_land is True
    cfg.validate_strict()


def test_multilayer_land_still_rejected_on_spectral():
    """The SPECTRAL standalone path keeps the early rejection (passive land
    tile, no soil-column stepping wired there)."""
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical",
            "--truncation", "21", "--discretization", "spectral",
            "--use-multilayer-land",
        ]), parser)


def test_clm_ml_rejected_on_mpas_but_two_leaf_is_not():
    """Only ``clm_ml`` is refused on the MPAS lane.

    It needs the coupled pipeline's per-column canopy grid threading, which
    this lane does not have, so selecting it must fail early rather than
    silently run something else. ``two_leaf`` is not refused: the MPAS land
    step dispatches to it, and refusing it would leave a resistance-based land
    surface unreachable on the lane the AMIP campaign runs on.

    SCOPE: this pins the ARGUMENT GUARD, nothing downstream. Whether the
    canopy's solved humidity and fluxes actually reach the atmosphere is a
    separate question — that hand-over sits behind its own switch, which
    defaults off — and is pinned by the land-boundary tests, not here.
    """
    parser = build_arg_parser()
    mpas_args = ["--dataset", "analytical",
                 "--grid-type", "mpas", "--discretization", "mpas",
                 "--use-multilayer-land", "--land-surface-scheme"]
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args(mpas_args + ["clm_ml"]), parser)
    args = _postprocess_args(parser.parse_args(mpas_args + ["two_leaf"]),
                             parser)
    assert args.land_surface_scheme == "two_leaf"


def test_clm_surfdata_path_flows_to_config():
    """--clm-surfdata-path round-trips into ExperimentConfig (empty default =>
    UCAR download; a set path lets a compute node with no internet use a staged
    surfdata NetCDF for the multilayer land)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.clm_surfdata_path == ""

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--clm-surfdata-path", "/data/clm_surfdata.nc",
    ]), parser))
    assert cfg.clm_surfdata_path == "/data/clm_surfdata.nc"


def test_transient_land_cover_flags_flow_to_config():
    """--transient-land-cover / --land-cover-surfdata round-trip into
    ExperimentConfig (off + empty by default => static single-year cover)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.transient_land_cover is False
    assert cfg_default.land_cover_surfdata == ""

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--land-mask-file", "lsm.nc", "--use-multilayer-land",
        "--transient-land-cover",
        "--land-cover-surfdata", "/data/luh2_transient_surfdata.nc",
    ]), parser))
    assert cfg.transient_land_cover is True
    assert cfg.land_cover_surfdata == "/data/luh2_transient_surfdata.nc"


def test_transient_land_cover_validate_strict_requires_multilayer_and_surfdata():
    """validate_strict() rejects transient cover without a multilayer tile or
    without a surfdata path — both would silently no-op the requested LULC."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--land-mask-file", "lsm.nc", "--use-multilayer-land",
        "--transient-land-cover",
        "--land-cover-surfdata", "/data/luh2_transient_surfdata.nc",
    ]), parser))._replace(ml_pipeline=True)
    cfg.validate_strict()  # complete config: no error

    # transient cover but no surfdata path -> reject
    with pytest.raises(ValueError, match="land_cover_surfdata"):
        cfg._replace(land_cover_surfdata="").validate_strict()
    # transient cover but slab land (no multilayer) -> reject
    with pytest.raises(ValueError, match="use_multilayer_land"):
        cfg._replace(use_multilayer_land=False).validate_strict()


def test_era5_allow_flat_phis_flows_to_config():
    """--era5-allow-flat-phis round-trips; the default REFUSES a store
    without surface geopotential (decision C, 2026-10-02)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.era5_allow_flat_phis is False
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--era5-allow-flat-phis"]), parser))
    assert cfg.era5_allow_flat_phis is True


def test_land_ic_path_flows_to_config():
    """--land-ic round-trips into ExperimentConfig.land_ic_path (#746): a
    spun-up MultiLayerLandState restart from run_land_spinup replaces the
    cold-start soil column in a coupled multilayer AMIP run."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_ic_path == ""

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--land-ic", "/scratch/land_spinup/land_ic.npz",
    ]), parser))
    assert cfg.land_ic_path == "/scratch/land_spinup/land_ic.npz"


def test_snow_albedo_feedback_flag_flows_to_config():
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.snow_albedo_feedback is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--snow-albedo-feedback",
    ]), parser))
    assert cfg_on.snow_albedo_feedback is True


def test_moisture_advection_flag_flows_to_config():
    """Issue #771: resolved-wind moisture advection is OPT-IN (default OFF,
    bit-identical legacy path); --moisture-advection turns it on."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.moisture_advection is False   # default off

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--moisture-advection",
    ]), parser))
    assert cfg_on.moisture_advection is True

    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-moisture-advection",
    ]), parser))
    assert cfg_off.moisture_advection is False


def test_radiation_column_chunk_flag_flows_to_config():
    """--radiation-column-chunk round-trips into ExperimentConfig
    (rrtmgp_column_chunk_size). 0 (default) = off / byte-identical; a >0 value
    caps the rrtmgp XLA compile time by mapping the solve over fixed-size
    column blocks (numerically exact — radiation columns are independent)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.rrtmgp_column_chunk_size == 0

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--radiation-column-chunk", "256",
    ]), parser))
    assert cfg.rrtmgp_column_chunk_size == 256


def test_land_gs_max_flag_flows_to_config():
    """--land-gs-max round-trips into ExperimentConfig (the global stomatal
    canopy-conductance calibration knob for land ET, issue #730). Default 0.3
    matches StomataConfig.gs_max; a lower value raises canopy resistance."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_gs_max == 0.3

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-gs-max", "0.15",
    ]), parser))
    assert cfg.land_gs_max == 0.15


def test_land_gs_max_validate_strict_rejects_nonpositive_or_nonfinite():
    """validate_strict() rejects a non-positive / non-finite gs_max — such a
    value would zero or NaN the entire land latent-heat flux."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    for bad in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="land_gs_max"):
            cfg._replace(land_gs_max=bad).validate_strict()


def test_land_interface_flux_flag_flows_to_config():
    """--land-interface-flux round-trips into ExperimentConfig; default is the
    byte-identical 'legacy_dual'; 'unified' selects the single-flux-law slab
    SEB (one flux law at the land-air interface; the semi-implicit
    discretization term remains — see _step_slab_land)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_interface_flux == "legacy_dual"

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-interface-flux", "unified",
        "--turbulence", "holtslag_boville", "--slab-land-active",
        "--topography", "etopo",
    ]), parser))
    assert cfg.land_interface_flux == "unified"
    cfg.validate_strict()

    # slab_land_active over FLAT topography derives f_land == 0 (no land) —
    # 'unified' would silently never step; validate_strict must reject it
    # (codex R2 finding: the tile-presence gate must see through the flag).
    flat = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-interface-flux", "unified",
        "--turbulence", "holtslag_boville", "--slab-land-active",
    ]), parser))
    with pytest.raises(ValueError, match="land_interface_flux"):
        flat.validate_strict()

    # Unknown value is rejected by argparse choices (before validate_strict).
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical",
                           "--land-interface-flux", "both"])


def test_land_interface_flux_unified_requires_turbulence():
    """validate_strict rejects unified without a turbulence scheme (there is
    no atmosphere-side surface-layer law to unify with)."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-interface-flux", "unified",
        "--turbulence", "none", "--slab-land-active",
        "--topography", "etopo",
    ]), parser))
    with pytest.raises(ValueError, match="land_interface_flux"):
        cfg.validate_strict()


def test_c_land_flag_flows_to_config():
    """--c-land round-trips into ExperimentConfig.C_land (previously the
    config field was silently inert — never threaded to the pipeline)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.C_land == 2.0e5

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--c-land", "5e5",
    ]), parser))
    assert cfg.C_land == 5.0e5
    cfg.validate_strict()

    bad = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--c-land", "0.0",
    ]), parser))
    with pytest.raises(ValueError, match="C_land"):
        bad.validate_strict()


def test_land_soil_moisture_init_frac_flag_flows_to_config():
    """--land-soil-moisture-init-frac round-trips (issue #730 drier-cold-start
    knob); default 0.5 is byte-identical to the init default."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_soil_moisture_init_frac == 0.5

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-soil-moisture-init-frac", "0.25",
    ]), parser))
    assert cfg.land_soil_moisture_init_frac == 0.25
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="land_soil_moisture_init_frac"):
            cfg._replace(land_soil_moisture_init_frac=bad).validate_strict()


def test_land_canopy_max_iters_flag_flows_to_config():
    """--land-canopy-max-iters round-trips; default 60 equals the canopy
    solver's own cap (byte-identical when unchanged); the driver hands it to
    the two-leaf scheme config."""
    import inspect

    from legoesm.driver.model_driver import ModelDriver
    from legoesm.land.canopy.config import CanopyConfig
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_canopy_max_iters == 60 == CanopyConfig().max_iters
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-canopy-max-iters", "10",
    ]), parser))
    assert cfg.land_canopy_max_iters == 10
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="land_canopy_max_iters"):
            cfg._replace(land_canopy_max_iters=bad).validate_strict()
    # the calibrated decks (land_calibrated_physics) accept any cap: the cap
    # is a solver setting, not one of the values the tables were fitted under
    cfg._replace(land_canopy_max_iters=10).validate_strict()
    from legoesm.driver.model_driver import build_multilayer_land_tile
    assert "build_multilayer_land_tile(" in inspect.getsource(
        ModelDriver._setup_multilayer_land)
    src = inspect.getsource(build_multilayer_land_tile)
    assert "max_iters=int(config.land_canopy_max_iters)" in src
    # ... and the calibration applied right after it must not put 60 back
    from legoesm.land.config import (
        MultiLayerLandConfig, apply_biophysics_lmip_two_leaf,
    )
    from legoesm.land.surface_scheme import TwoLeafCanopyConfig
    base = MultiLayerLandConfig(surface_scheme=TwoLeafCanopyConfig(max_iters=10))
    cal = apply_biophysics_lmip_two_leaf(base)
    assert isinstance(cal.surface_scheme, TwoLeafCanopyConfig)
    assert cal.surface_scheme.max_iters == 10
    assert cal.surface_scheme.LE_module == TwoLeafCanopyConfig().LE_module


def test_land_surface_scheme_flag_flows_to_config():
    """--land-surface-scheme round-trips (issue #730 two-leaf canopy selector).

    The DEFAULT is now the two-leaf canopy. It used to be SimpleSEB, which
    measurement retired: on a well-watered column SimpleSEB evaporates at
    potential with stomata off, and with them on its humidity gradient
    self-extinguishes.

    The config carries "two_leaf" either way. A canopy needs a multilayer land
    tile to run inside, and when there is none the DRIVER resolves back to
    SimpleSEB and warns at setup — the config value is not rewritten, so that
    fallback is not visible here.
    """
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_surface_scheme == "two_leaf"
    cfg_ml_default = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--use-multilayer-land",
        "--land-mask-file", "lsm.nc",
    ]), parser))
    assert cfg_ml_default.land_surface_scheme == "two_leaf"

    # Canopy schemes require --use-multilayer-land (they run inside the multilayer
    # land tile); the flag round-trips with it set.
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-surface-scheme", "two_leaf",
        "--use-multilayer-land",
    ]), parser))
    assert cfg.land_surface_scheme == "two_leaf"

    # clm_ml is a first-class selector (S4-AMIP plumbing); validate_strict must
    # ACCEPT it (the coupled ncol>1 capability gate lives in the driver setup,
    # not here — single-point CLM-ML runs today via run_lmip).
    cfg_clm = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-surface-scheme", "clm_ml",
        "--use-multilayer-land", "--land-mask-file", "lsm.nc",
    ]), parser))._replace(ml_pipeline=True)
    assert cfg_clm.land_surface_scheme == "clm_ml"
    cfg_clm.validate_strict()  # must not raise


def test_clm_ml_use_surfdata_pft_flag_flows_to_config():
    """--clm-ml-use-surfdata-pft round-trips (per-column dominant PFT for CLM-ML ->
    mixed-PFT columns handled by the group-by-structure scan).  Default off."""
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.clm_ml_use_surfdata_pft is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-surface-scheme", "clm_ml",
        "--use-multilayer-land", "--clm-ml-use-surfdata-pft",
    ]), parser))
    assert cfg_on.clm_ml_use_surfdata_pft is True


def test_canopy_scheme_requires_multilayer_land():
    """A canopy surface scheme without --use-multilayer-land is a hard CLI error,
    not a silent drop to the slab land (dispatch-hardening)."""
    parser = build_arg_parser()
    for scheme in ("two_leaf", "clm_ml"):
        argv = ["--dataset", "analytical", "--land-surface-scheme", scheme]
        with pytest.raises(SystemExit):
            _postprocess_args(parser.parse_args(argv), parser, argv)
    # simple_seb is a no-op on the slab and is NOT gated.  (It is no longer the
    # default — the two-leaf canopy is — but an EXPLICIT canopy request without
    # the tile is still refused, which is what the loop above checks.)
    _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-surface-scheme", "simple_seb",
    ]), parser)


def test_sponge_flags_flow_to_config():
    """--sponge / --sponge-coeff-per-day / --sponge-sigma-top round-trip (#836
    top-of-atmosphere sponge); default OFF with the config default coeff/base."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.sponge_enabled is False
    assert cfg_default.sponge_coeff_per_day == 2.0
    assert cfg_default.sponge_sigma_top == 0.15

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--sponge",
        "--sponge-coeff-per-day", "4.0", "--sponge-sigma-top", "0.2",
    ]), parser))
    assert cfg.sponge_enabled is True
    assert cfg.sponge_coeff_per_day == 4.0
    assert cfg.sponge_sigma_top == 0.2


def test_hard_sat_override_flags_flow_and_validate():
    """--hard-sat-adjust-threshold / --hard-sat-max-heating-k round-trip;
    gate + spec-bounds enforcement (day-137 drain-capacity lever)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.hard_sat_adjust_threshold is None
    assert cfg_default.hard_sat_max_heating_K is None

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--hard-saturation-adjustment",
        "--hard-sat-max-heating-k", "10.0",
        "--hard-sat-adjust-threshold", "1.05",
    ]), parser))
    assert cfg.hard_sat_max_heating_K == 10.0
    assert cfg.hard_sat_adjust_threshold == 1.05
    cfg.validate_strict()

    # Override without the boolean gate -> refused (silently-inert config).
    cfg_nogate = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--hard-sat-max-heating-k", "10.0",
    ]), parser))
    with pytest.raises(ValueError, match="hard_saturation_adjustment=True"):
        cfg_nogate.validate_strict()

    # Spec bounds enforced.
    cfg_oob = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--hard-saturation-adjustment",
        "--hard-sat-max-heating-k", "80.0",
    ]), parser))
    with pytest.raises(ValueError, match="hard_sat_max_heating_K"):
        cfg_oob.validate_strict()


def test_mpas_land_boundary_flags_flow_to_config():
    """--mpas-land-lapse-k-per-km / --mpas-land-beta round-trip (MPAS land
    surface boundary, 2026-07-23 speckle fix); defaults byte-identical OFF."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_lapse_K_per_km == 0.0
    assert cfg_default.land_beta is None

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--grid-type", "voronoi", "--discretization", "mpas",
        "--mpas-land-lapse-k-per-km", "6.5", "--mpas-land-beta", "0.6",
    ]), parser))
    assert cfg.land_lapse_K_per_km == 6.5
    assert cfg.land_beta == 0.6
    # validate_strict is exercised in test_mpas_land_boundary (the bare CLI
    # invocation here has topography='flat', which the inert-corner guard
    # correctly refuses).


def test_mpas_qv_smoothing_flag_flows_to_config():
    """--mpas-qv-smooth-del2-m2s round-trip (MPAS horizontal moisture
    smoothing, 2026-07-23 speckle fix); default byte-identical OFF."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.mpas_qv_smooth_del2_m2s == 0.0

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--grid-type", "voronoi", "--discretization", "mpas",
        "--mpas-qv-smooth-del2-m2s", "2e5",
    ]), parser))
    assert cfg.mpas_qv_smooth_del2_m2s == 2.0e5
    # validate_strict bounds/lane guards live in test_mpas_qv_smoothing.


def test_snow_albedo_ageing_flags_flow_to_config():
    """--snow-age-activation-K and --land-snow-tau-days round-trip.

    Both exist because every snow-covered polar cell measured the fully-aged
    albedo 0.521 against an observed 0.70-0.82, and an arm moving the activation
    temperature ALONE left it unchanged: the e-folding time is the binding
    parameter and used to be a hardcoded calibrated constant no run could
    select.  Neither had a round-trip test before.
    """
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.snow_age_activation_K is None
    assert cfg_default.land_snow_tau_days == 150.0

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--snow-age-activation-K", "5000",
        "--land-snow-tau-days", "60",
    ]), parser))
    assert cfg.snow_age_activation_K == 5000.0
    assert cfg.land_snow_tau_days == 60.0
    cfg.validate_strict()


def test_land_soil_freeze_thaw_round_trip_and_decks():
    """The flag reaches ExperimentConfig both ways, and each deck states its
    value explicitly: production ON (user 2026-09-26), the preserved old deck
    OFF so it still reproduces the arms it exists for."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_soil_freeze_thaw is False
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--land-soil-freeze-thaw"]), parser))
    assert cfg1.land_soil_freeze_thaw is True
    cfg2 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--no-land-soil-freeze-thaw"]), parser))
    assert cfg2.land_soil_freeze_thaw is False
    for deck, want in (("amip_production.yaml", True),
                       ("amip_sundqvist_l36.yaml", False)):
        p = build_arg_parser()
        rows = load_yaml_config(str(_repo_root() / "config" / "amip" / deck), p)
        assert rows.get("land_soil_freeze_thaw") is want, deck
        p.set_defaults(**rows)
        cfg = build_config_from_args(_postprocess_args(
            p.parse_args(_AMIP_DUMMY_PATHS), p))
        assert cfg.land_soil_freeze_thaw is want, deck


def test_land_soil_water_numerics_round_trip_deck_and_range():
    """The air-entry head reaches ExperimentConfig, production states it
    explicitly (user 2026-10-14), and illegal values are refused before the run."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land"]
    f = ("land_soil_vg_air_entry_m",)
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert tuple(getattr(cfg0, k) for k in f) == (-0.02,)
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(base + [
        "--land-soil-vg-air-entry-m", "0"]), parser))
    assert tuple(getattr(cfg1, k) for k in f) == (0.0,)
    try:                                         # 0.0 = classic vG: legal
        cfg1.validate_strict()
    except ValueError as exc:                    # (this bare deck has no land mask)
        assert "land_soil_" not in str(exc), exc
    p = build_arg_parser()
    rows = load_yaml_config(str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert tuple(rows.get(k) for k in f) == (-0.02,)
    for flag, bad in (("--land-soil-vg-air-entry-m", "0.01"),
                      ("--land-soil-vg-air-entry-m", "nan"),
                      ("--land-soil-vg-air-entry-m", "-inf")):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args(
            base + [f"{flag}={bad}"]), parser))
        with pytest.raises(ValueError, match=flag[2:].replace("-", "_")):
            cfg.validate_strict()
    slab = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--land-soil-vg-air-entry-m", "-0.05"]), parser))
    with pytest.raises(ValueError, match="requires use_multilayer_land"):
        slab.validate_strict()


def test_land_ice_sheet_firn_density_round_trip_and_range():
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land", "--land-soil-freeze-thaw"]
    get = lambda *a: build_config_from_args(_postprocess_args(parser.parse_args([*a]), parser))
    f, flag = "land_ice_sheet_firn_density_kg_m3", "--land-ice-sheet-firn-density-kg-m3"
    assert getattr(get(*base), f) is None and getattr(get(*base, flag, "400"), f) == 400.0
    for bad in ("250", "700", "nan"):
        with pytest.raises(ValueError, match=f):
            get(*base, f"{flag}={bad}").validate_strict()
    for off in (["--dataset", "analytical"], base[:3]):             # no soil column; pore water never frozen
        with pytest.raises(ValueError, match=f"{f} requires use_multilayer_land"):
            get(*off, flag, "400").validate_strict()


def test_land_soil_ice_impedance_exponent_round_trip_deck_and_range():
    """CLM5 e_ice reaches ExperimentConfig, production states it explicitly
    (user 2026-09-28), and a value outside [0, 10] is refused."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_soil_ice_impedance_exponent == 6.0
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--land-soil-ice-impedance-exponent", "3.5"]), parser))
    assert cfg1.land_soil_ice_impedance_exponent == 3.5
    p = build_arg_parser()
    rows = load_yaml_config(str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert rows.get("land_soil_ice_impedance_exponent") == 6.0
    for bad in ("-1", "11", "nan"):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args(
            base + ["--land-soil-ice-impedance-exponent", bad]), parser))
        with pytest.raises(ValueError, match="land_soil_ice_impedance_exponent"):
            cfg.validate_strict()
    slab = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--land-soil-ice-impedance-exponent", "3"]), parser))
    with pytest.raises(ValueError, match="requires use_multilayer_land"):
        slab.validate_strict()


def test_land_soil_freeze_thaw_without_multilayer_land_is_refused():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--land-soil-freeze-thaw"]), parser))
    with pytest.raises(ValueError, match="land_soil_freeze_thaw"):
        cfg.validate_strict()


def test_land_canopy_flags_round_trip_and_production_pin():
    """--land-canopy-stress-b0 / --land-canopy-interception reach
    ExperimentConfig both ways, and the production deck pins the current
    values (b0 stressed, interception off)."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land",
            "--land-surface-scheme", "two_leaf"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_canopy_stress_b0 is True
    assert cfg0.land_canopy_interception is False
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--no-land-canopy-stress-b0", "--land-canopy-interception"]),
        parser))
    assert cfg1.land_canopy_stress_b0 is False
    assert cfg1.land_canopy_interception is True
    try:   # flat analytical topography fails validation for its own reason
        cfg1.validate_strict()
    except ValueError as e:
        assert "land_canopy" not in str(e)
    p = build_arg_parser()
    rows = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert rows.get("land_canopy_stress_b0") is True
    assert rows.get("land_canopy_interception") is False


@pytest.mark.parametrize("flag", ["--land-canopy-interception",
                                  "--no-land-canopy-stress-b0"])
def test_land_canopy_flags_without_two_leaf_are_refused(flag):
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--use-multilayer-land",
         "--land-surface-scheme", "simple_seb", flag]), parser))
    with pytest.raises(ValueError, match="two_leaf"):
        cfg.validate_strict()


def test_land_snow_insulation_round_trip_and_production_deck():
    """The snow-thermal-node flag reaches ExperimentConfig both ways, and the
    production deck records it explicitly OFF (user 2026-10-03)."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_snow_insulation is False
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--land-snow-insulation"]), parser))
    assert cfg1.land_snow_insulation is True
    cfg2 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--no-land-snow-insulation"]), parser))
    assert cfg2.land_snow_insulation is False
    p = build_arg_parser()
    rows = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert rows.get("land_snow_insulation") is False
    p.set_defaults(**rows)
    cfg = build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS), p))
    assert cfg.land_snow_insulation is False


def test_land_snow_insulation_with_clm_ml_canopy_is_refused():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--use-multilayer-land",
         "--land-snow-insulation"]), parser))._replace(land_surface_scheme="clm_ml")
    with pytest.raises(ValueError, match="land_snow_insulation is not supported"):
        cfg.validate_strict()


def test_land_snow_insulation_with_simple_seb_is_accepted():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--use-multilayer-land",
         "--land-surface-scheme", "simple_seb",
         "--land-snow-insulation"]), parser))
    assert cfg.land_snow_insulation and cfg.land_surface_scheme == "simple_seb"
    try:          # this bare analytical deck fails other checks (no land mask)
        cfg.validate_strict()
    except ValueError as err:
        assert "land_snow_insulation" not in str(err)


def test_land_snow_insulation_with_layered_snowpack_is_refused():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--use-multilayer-land",
         "--land-surface-scheme", "two_leaf", "--land-snow-scheme", "layered",
         "--land-snow-insulation"]), parser))
    with pytest.raises(ValueError, match="carries its own snow heat"):
        cfg.validate_strict()


def test_land_snow_insulation_without_multilayer_land_is_refused():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--land-snow-insulation"]), parser))
    with pytest.raises(ValueError, match="land_snow_insulation"):
        cfg.validate_strict()


@pytest.mark.parametrize("bad", ["0.1", "500"])
def test_land_snow_tau_days_out_of_range_is_refused(bad):
    """0.5 d is melting spring snow and 400 d spans the cold plateau; outside
    that the value is not a snow-ageing timescale."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-snow-tau-days", bad]), parser))
    with pytest.raises(ValueError, match="land_snow_tau_days"):
        cfg.validate_strict()


def test_snow_albedo_responds_to_the_ageing_timescale():
    """The parameter must be load-bearing, not merely present: at a fixed snow
    age, lengthening the e-folding time has to RAISE the albedo, and at the
    calibrated 3.674 days a two-month-old pack has to sit on its floor -- which
    is the defect that motivated the knob."""
    import jax.numpy as jnp
    from legoesm.surface_albedo import LandAlbedoConfig, snow_albedo
    age_s = jnp.asarray([60.0 * 86400.0])
    short = LandAlbedoConfig(tau_snow_decay=3.674 * 86400.0)
    long_ = LandAlbedoConfig(tau_snow_decay=60.0 * 86400.0)
    a_short = float(snow_albedo(age_s, short)[0])
    a_long = float(snow_albedo(age_s, long_)[0])
    assert a_short == pytest.approx(short.alpha_snow_min, abs=1e-3)
    assert a_long > a_short + 0.05


def test_latlon_qv_smooth_flag_flows_to_config():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg.latlon_qv_smooth_del4_m4s == 0.0
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--latlon-qv-smooth-del4-m4s", "5e13",
    ]), parser))
    assert cfg.latlon_qv_smooth_del4_m4s == 5e13


def test_mpas_qv_biharmonic_flag_flows_to_config():
    """--mpas-qv-smooth-del4-m4s round-trip (scale-selective companion to the
    Laplacian, 2026-09-11); default OFF, and the two coefficients are
    independent so an arm can move one without the other."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.mpas_qv_smooth_del4_m4s == 0.0

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--grid-type", "voronoi", "--discretization", "mpas",
        "--mpas-qv-smooth-del4-m4s", "3.6e14",
    ]), parser))
    assert cfg.mpas_qv_smooth_del4_m4s == 3.6e14
    assert cfg.mpas_qv_smooth_del2_m2s == 0.0


def test_mpas_land_beta_soil_flag_flows_to_config():
    """--mpas-land-beta-soil round-trip (#1312 phase 2b traced beta_soil);
    default byte-identical OFF, --no- form revertible from a YAML True."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_beta_soil is False

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--grid-type", "voronoi", "--discretization", "mpas",
        "--use-multilayer-land", "--mpas-land-beta-soil",
    ]), parser))
    assert cfg.land_beta_soil is True

    parser2 = build_arg_parser()
    parser2.set_defaults(land_beta_soil=True)   # simulates a YAML pin
    cfg_off = build_config_from_args(_postprocess_args(parser2.parse_args([
        "--dataset", "analytical", "--no-mpas-land-beta-soil",
    ]), parser2))
    assert cfg_off.land_beta_soil is False
    # validate_strict inert-corner guards live in
    # test_mpas_multilayer_land_port (refusal without multilayer land).
def test_mpas_land_stress_from_land_flag_flows_to_config():
    """--mpas-land-stress-from-land round-trip; unset = AUTO (None), resolved
    from the run's eligibility; --no-... is an explicit off."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_stress_from_land is None
    for flag, want in (("--mpas-land-stress-from-land", True),
                       ("--no-mpas-land-stress-from-land", False)):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", flag]), parser))
        assert cfg.land_stress_from_land is want


def test_mpas_ocean_flux_on_ocean_surface_flag_flows_to_config():
    """--mpas-ocean-flux-on-ocean-surface round-trip; unset = auto (None)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.ocean_flux_on_ocean_surface is None
    for flag, want in (("--mpas-ocean-flux-on-ocean-surface", True),
                       ("--no-mpas-ocean-flux-on-ocean-surface", False)):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", flag]), parser))
        assert cfg.ocean_flux_on_ocean_surface is want


def test_sea_ice_flux_split_flag_flows_to_config():
    """--sea-ice-flux-split round-trip; unset = auto (None)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.sea_ice_flux_split is None
    for flag, want in (("--sea-ice-flux-split", True),
                       ("--no-sea-ice-flux-split", False)):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", flag]), parser))
        assert cfg.sea_ice_flux_split is want


def test_sea_ice_tile_law_flag_flows_to_config():
    """--sea-ice-tile-law round-trip; unset = the experiment default."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.sea_ice_tile_law == ExperimentConfig().sea_ice_tile_law
    for want in ("ocean", "tiled", "ice_most", "cice"):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--sea-ice-tile-law", want]), parser))
        assert cfg.sea_ice_tile_law == want


def test_land_surface_scheme_validate_strict_rejects_unknown():
    """validate_strict() rejects an unknown surface scheme (dispatch hardening —
    a typo must fail early, not silently fall through in model_driver)."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    with pytest.raises(ValueError, match="land_surface_scheme"):
        cfg._replace(land_surface_scheme="two_leff").validate_strict()


def test_orbital_insolation_flag_flows_to_config():
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.orbital_insolation is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--orbital-insolation",
    ]), parser))
    assert cfg_on.orbital_insolation is True


def test_orbit_flags_round_trip_and_validate():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--orbital-insolation",
        "--orbit-eccentricity", "0.05", "--orbit-obliquity", "60",
        "--orbit-perihelion", "90",
    ]), parser))
    assert (cfg.orbit_eccentricity, cfg.orbit_obliquity_deg,
            cfg.orbit_long_perihelion_deg, cfg.orbit_year) == (0.05, 60.0, 90.0, None)
    cfg.validate_strict()
    cfg_y = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--orbital-insolation", "--orbit-year", "-4050",
    ]), parser))
    assert cfg_y.orbit_year == -4050
    cfg_y.validate_strict()
    with pytest.raises(ValueError, match="orbital_insolation"):
        build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--orbit-obliquity", "60",
        ]), parser)).validate_strict()


def test_geography_flags_round_trip():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--geography", "ridge.nc",
        "--geography-regrid", "binned", "--geography-barrier-width-cells", "3",
    ]), parser))
    assert (cfg.geography, cfg.geography_regrid,
            cfg.geography_barrier_width_cells) == ("ridge.nc", "binned", 3)
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert (off.geography, off.geography_regrid,
            off.geography_barrier_width_cells) == ("", "", 1)


def test_convective_cloud_boolean_optional_action_can_disable_config_default():
    """--no-convective-cloud must override a config-file-enabled default.

    convective_cloud is BooleanOptionalAction (not store_true): a YAML
    ``--config`` (e.g. amip_production.yaml) sets convective_cloud=True via
    parser.set_defaults, and a store_true flag could never turn that back OFF
    from the CLI. This guards the paired --convective-cloud / --no-convective-cloud
    behaviour AND the set_defaults(True) + --no-... override that the AMIP-optimal
    (prescribed-SST) run relies on.
    """
    parser = build_arg_parser()
    # default (no flag): OFF, and flows to the config
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.convective_cloud is False

    # explicit --convective-cloud: ON (backward-compatible with the old store_true)
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convective-cloud",
    ]), parser))
    assert cfg_on.convective_cloud is True

    # the NEW capability: a config default of True (as amip_production.yaml sets)
    # can be turned OFF with --no-convective-cloud (impossible under store_true).
    parser2 = build_arg_parser()
    parser2.set_defaults(convective_cloud=True)          # simulates the YAML default
    assert parser2.parse_args(["--dataset", "analytical"]).convective_cloud is True
    cfg_off = build_config_from_args(_postprocess_args(parser2.parse_args([
        "--dataset", "analytical", "--no-convective-cloud",
    ]), parser2))
    assert cfg_off.convective_cloud is False


def test_build_config_includes_joint_physics_parameterization_flags():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--radiation", "rrtmgp",
        "--convection", "mass_flux",
        "--turbulence", "louis",
        "--gravity-wave-drag", "rayleigh",
        "--time-var", "month",
        "--lat-var", "ylat",
        "--lon-var", "xlon",
        "--held-suarez-forcing",
        "--physics-parameterization", "ml",
        "--physics-parameterization-checkpoint", "physics.eqx",
        "--physics-parameterization-stats", "physics_stats.npz",
        "--physics-parameterization-hidden-dim", "192",
        "--physics-parameterization-layers", "4",
        "--physics-parameterization-seed", "7",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.radiation == "rrtmg"
    assert cfg.convection == "mass_flux"
    assert cfg.turbulence == "louis"
    assert cfg.gravity_wave_drag == "rayleigh"
    assert cfg.time_var == "month"
    assert cfg.lat_var == "ylat"
    assert cfg.lon_var == "xlon"
    assert cfg.held_suarez_forcing is True
    assert cfg.physics_parameterization == "ml"
    assert cfg.physics_parameterization_checkpoint == "physics.eqx"
    assert cfg.physics_parameterization_stats == "physics_stats.npz"
    assert cfg.physics_parameterization_hidden_dim == 192
    assert cfg.physics_parameterization_layers == 4
    assert cfg.physics_parameterization_seed == 7


def test_enable_latlon_spmd_flag_flows_to_config():
    """--enable-latlon-spmd round-trips into ExperimentConfig (default off)."""
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--time-var", "month",
            "--lat-var", "ylat", "--lon-var", "xlon"]
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(base), parser))
    assert cfg_off.enable_latlon_spmd is False

    cfg_on = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--enable-latlon-spmd"]), parser))
    assert cfg_on.enable_latlon_spmd is True


def test_latlon_spmd_compiled_segments_flag_flows_to_config():
    """--latlon-spmd-compiled-segments (M2b) round-trips into
    ExperimentConfig (default off), and validate_strict rejects it without
    --enable-latlon-spmd (silent-no-op hardening) while accepting the pair."""
    import pytest

    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--time-var", "month",
            "--lat-var", "ylat", "--lon-var", "xlon"]
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(base), parser))
    assert cfg_off.latlon_spmd_compiled_segments is False

    cfg_on = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--enable-latlon-spmd", "--grid-type",
                                  "latlon", "--latlon-spmd-compiled-segments"]),
        parser))
    assert cfg_on.latlon_spmd_compiled_segments is True
    assert cfg_on.enable_latlon_spmd is True
    cfg_on.validate_strict()                       # valid pair passes

    cfg_orphan = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--latlon-spmd-compiled-segments"]), parser))
    assert cfg_orphan.latlon_spmd_compiled_segments is True
    with pytest.raises(ValueError, match="requires\\s+enable_latlon_spmd"):
        cfg_orphan.validate_strict()


def test_convection_cli_choices_match_config_single_source():
    """--convection CLI choices MUST equal the driver config's authoritative
    VALID_CONVECTION_SCHEMES.  Regression guard: a stale hardcoded CLI choices
    list ({none,sbm,dca,kuo,mass_flux,edmf}) once rejected --convection tiedtke
    while ExperimentConfig.validate_strict accepted it, so every tiedtke AMIP
    job died at argparse."""
    from legoesm.driver.config import VALID_CONVECTION_SCHEMES

    parser = build_arg_parser()
    conv = next(a for a in parser._actions if a.dest == "convection")
    assert set(conv.choices) == set(VALID_CONVECTION_SCHEMES)
    # the profile-prognostic schemes wired in #477 must be selectable
    for scheme in ("tiedtke", "bechtold", "zhang_mcfarlane",
                   "kain_fritsch", "emanuel"):
        assert scheme in conv.choices


def test_convection_tiedtke_parses_and_flows_to_config():
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--convection", "tiedtke"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.convection == "tiedtke"


def test_build_config_includes_surfdata_path():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--land-mask-file", "sftlf.nc",
        "--surfdata", "legoesm_surfdata.nc",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.land_mask_path == "sftlf.nc"
    assert cfg.surfdata_path == "legoesm_surfdata.nc"


def test_build_config_surfdata_defaults_empty():
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.surfdata_path == ""


def test_surfdata_without_land_mask_warns(capsys):
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--surfdata", "sd.nc"])
    _postprocess_args(args, parser)
    assert "ignored without --land-mask-file" in capsys.readouterr().out


def test_joint_parameterization_requires_mass_flux_and_louis():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--physics-parameterization", "ml",
        "--physics-parameterization-checkpoint", "physics.eqx",
        "--physics-parameterization-stats", "physics_stats.npz",
    ])
    with pytest.raises(SystemExit):
        _postprocess_args(args, parser)


def test_precision_flag_flows_to_config_and_validates():
    parser = build_arg_parser()
    for mode in ("fp32", "fp64", "mixed"):
        args = parser.parse_args(["--dataset", "analytical",
                                  "--precision", mode])
        args = _postprocess_args(args, parser)
        cfg = build_config_from_args(args)
        assert cfg.precision == mode
        cfg.validate_strict()  # membership-validated scheme Literal


def test_precision_default_is_fp32():
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]),
                             parser)
    assert build_config_from_args(args).precision == "fp32"


def test_precision_unknown_mode_rejected():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical", "--precision", "bf16"])


def test_spectral_postprocess_promotes_gaussian_grid():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--discretization", "spectral",
        "--truncation", "42",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.grid.grid_type == "gaussian"
    assert cfg.grid.resolution == 42
    assert cfg.dycore.discretization == "spectral"


def test_ic_era5_threads_through_to_config():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--ic", "era5",
        "--ic-path", "/tmp/era5_test.zarr",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.ic == "era5"
    assert cfg.ic_path == "/tmp/era5_test.zarr"


def test_ic_default_is_backward_compatible():
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.ic == "default"
    assert cfg.ic_path == ""


def test_ic_era5_without_ic_path_fails():
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--ic", "era5"])
    with pytest.raises(SystemExit):
        _postprocess_args(args, parser)


# ---------------------------------------------------------------------------
# --aerosol-ccn grid gating: MPAS is now wired (Phase C); spectral standalone
# is still blocked.
# ---------------------------------------------------------------------------

_AEROSOL_CCN_BASE = [
    "--dataset", "analytical",
    "--aerosol-ccn",
    "--aerosol-forcing", "external",
    "--aerosol-file", "/tmp/aer.nc",   # external forcing requires a file
    "--microphysics", "morrison",
]


def test_aerosol_ccn_allowed_on_mpas():
    parser = build_arg_parser()
    args = parser.parse_args(_AEROSOL_CCN_BASE + [
        "--grid-type", "voronoi",
        "--discretization", "mpas",
    ])
    # Must NOT raise now that the MPAS combined-physics path fills the
    # specified-Nc field.
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.nc_from_aerosol is True


def test_aerosol_ccn_still_blocked_on_spectral():
    parser = build_arg_parser()
    args = parser.parse_args(_AEROSOL_CCN_BASE + [
        "--discretization", "spectral",
    ])
    with pytest.raises(SystemExit):
        _postprocess_args(args, parser)


def test_aerosol_ccn_requires_external_forcing():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--aerosol-ccn",
        "--microphysics", "morrison", "--grid-type", "voronoi",
        "--discretization", "mpas",
    ])
    with pytest.raises(SystemExit):
        _postprocess_args(args, parser)
def test_surface_tiled_flags_flow_to_config():
    """--surface-tiled / --surface-z0-land round-trip into ExperimentConfig
    and validate together with --slab-land-active + --turbulence louis."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--land-mask-file", "land_mask.nc",
        "--turbulence", "louis",
        "--surface-bulk-scheme", "coare3",
        "--slab-land-active",
        "--surface-tiled",
        "--surface-z0-land", "0.15",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.surface_tiled is True
    assert cfg.surface_z0_land == 0.15
    assert cfg.slab_land_active is True
    assert cfg.turbulence == "louis"
    # The full combination must be self-consistent under strict validation.
    assert cfg.validate_strict() is None


def test_surface_tiled_defaults_off():
    """Without the flag, tiling is off (byte-identical legacy behaviour)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.surface_tiled is False


def test_surface_tiled_unsupported_turbulence_rejected():
    """--surface-tiled with a scheme that cannot consume the injected tiled
    surface_flux tuple (e.g. holtslag_boville) fails strict validation."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "holtslag_boville",
        "--slab-land-active",
        "--surface-tiled",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="surface_tiled.*louis"):
        cfg.validate_strict()


def test_run_amip_refuses_retired_clubb_lite():
    """clubb_lite is the LES-correction campaign's stand-in only."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "clubb_lite"]), parser)
    with pytest.raises(ValueError, match="'clubb'"):
        build_config_from_args(args)


@pytest.mark.parametrize("scheme", ["louis", "clubb"])
def test_surface_tiled_accepts_flux_consuming_schemes(scheme):
    """--surface-tiled validates with EVERY kernel that accepts the injected
    tiled surface_flux=(tau_x, tau_y, shflx, lhflx, ustar) BC: louis and the
    CLUBB family (clubb routes it through clubb_step's kinematic interface)."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--land-mask-file", "land_mask.nc",
        "--turbulence", scheme,
        "--surface-bulk-scheme", "coare3",
        "--slab-land-active",
        "--surface-tiled",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.turbulence == scheme
    assert cfg.validate_strict() is None


def test_soil_bucket_flags_flow_to_config():
    """--land-soil-bucket and its parameters round-trip into ExperimentConfig
    and validate together with an active land tile."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--land-mask-file", "land_mask.nc",
        "--turbulence", "louis",
        "--slab-land-active",
        "--land-soil-bucket",
        "--land-bucket-w-max", "120.0",
        "--land-beta-min", "0.2",
        "--land-bucket-w-init-frac", "0.4",
        "--land-k-infiltration", "3.3e-6",
        "--land-infil-suction-boost", "1.5",
        "--no-land-infiltration-excess",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    assert cfg.land_soil_bucket is True
    assert cfg.land_bucket_w_max == 120.0
    assert cfg.land_beta_min == 0.2
    assert cfg.land_bucket_w_init_frac == 0.4
    assert cfg.land_K_infiltration == 3.3e-6
    assert cfg.land_infil_suction_boost == 1.5
    assert cfg.land_infiltration_excess is False
    assert cfg.validate_strict() is None


def test_infiltration_params_reject_nan_and_negative():
    """NaN/negative infiltration params fail strict validation (NaN-safe guards:
    a bare ``x < 0`` would let NaN slip through and poison the infiltration cap)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--land-mask-file", "land_mask.nc", "--slab-land-active", "--land-soil-bucket"]),
        parser)
    base = build_config_from_args(args)
    assert base.validate_strict() is None          # baseline is valid
    for bad in (float("nan"), -1.0, 0.0):
        with pytest.raises(ValueError, match="land_K_infiltration"):
            base._replace(land_K_infiltration=bad).validate_strict()
    for bad in (float("nan"), -0.5):
        with pytest.raises(ValueError, match="land_infil_suction_boost"):
            base._replace(land_infil_suction_boost=bad).validate_strict()


def test_soil_bucket_defaults_off():
    """Without the flag, the bucket is off (byte-identical legacy behaviour)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.land_soil_bucket is False


def test_soil_bucket_requires_active_land_rejected():
    """--land-soil-bucket without an active land tile fails strict validation."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "louis",
        "--land-soil-bucket",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="land_soil_bucket.*land tile"):
        cfg.validate_strict()


def test_land_stomatal_beta_flag_flows_to_config():
    """--land-stomatal-beta round-trips and validates with the bucket on."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--land-mask-file", "land_mask.nc",
        "--turbulence", "louis",
        "--slab-land-active",
        "--land-soil-bucket",
        "--land-stomatal-beta",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.land_stomatal_beta is True
    assert cfg.validate_strict() is None


def test_land_stomatal_beta_defaults_off():
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    assert build_config_from_args(args).land_stomatal_beta is False


def test_land_stomatal_beta_requires_bucket_rejected():
    """--land-stomatal-beta without the bucket (no beta_soil) is rejected."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "louis",
        "--slab-land-active",
        "--land-stomatal-beta",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="land_stomatal_beta.*land_soil_bucket"):
        cfg.validate_strict()


def test_soil_bucket_rejects_bad_beta_min():
    """beta_min outside (0, 1] is rejected."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "louis",
        "--slab-land-active",
        "--land-soil-bucket",
        "--land-beta-min", "1.5",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="land_beta_min"):
        cfg.validate_strict()


def test_bechtold_cape_threshold_flows_to_config():
    """--bechtold-cape-threshold round-trips into ExperimentConfig and the
    Bechtold convection config (the coarse-resolution precip-deficit lever)."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--convection", "bechtold",
        "--bechtold-cape-threshold", "10.0",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.bechtold_cape_threshold == 10.0
    assert cfg.validate_strict() is None


def test_bechtold_rain_vapor_sink_flows_to_config_and_kernel():
    """The rain vapour-sink selector threads CLI -> ExperimentConfig ->
    BechtoldConfig; the default is the formation-local debit and the legacy
    vapour-mass spread stays selectable for the A/B; validate_strict refuses
    anything else."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert cfg.bechtold_rain_vapor_sink == "formation"
    cfg_legacy = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--convection", "bechtold",
         "--bechtold-rain-vapor-sink", "vapour_mass"]), parser))
    assert cfg_legacy.bechtold_rain_vapor_sink == "vapour_mass"
    with pytest.raises(ValueError, match="bechtold_rain_vapor_sink"):
        cfg._replace(bechtold_rain_vapor_sink="bogus").validate_strict()
    from legoesm.driver.physics_pipeline import _resolve_convection
    assert _resolve_convection(cfg)[1].rain_vapor_sink == "formation"
    assert _resolve_convection(cfg_legacy)[1].rain_vapor_sink == "vapour_mass"


def test_bechtold_subsidence_solve_flows_to_config():
    """--bechtold-subsidence-solve round-trips into ExperimentConfig (the
    day-65 blowup-bisect stability escape hatch); unset matches the
    BechtoldConfig default (byte-identical); unknown value rejected at
    the parser (choices) and by validate_strict membership."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--convection", "bechtold",
        "--bechtold-subsidence-solve", "advective",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.bechtold_subsidence_solve == "advective"
    assert cfg.validate_strict() is None

    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.bechtold_subsidence_solve == "implicit_flux"
    with pytest.raises(SystemExit):
        parser.parse_args(["--bechtold-subsidence-solve", "bogus"])
    with pytest.raises(ValueError, match="bechtold_subsidence_solve"):
        cfg._replace(bechtold_subsidence_solve="bogus").validate_strict()


def test_bechtold_cape_threshold_defaults_to_scheme_default():
    """Unset → matches BechtoldConfig.cape_threshold (byte-identical)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.bechtold_cape_threshold == 70.0


def test_bechtold_cape_threshold_rejects_negative():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--bechtold-cape-threshold", "-5.0",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="bechtold_cape_threshold"):
        cfg.validate_strict()


def test_issue484_new_amip_flags_flow_to_config():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--hyperdiff-scale", "1.25",
        "--div-damp-scale", "0.75",
        "--no-conservation-fixer",
        "--no-fix-mass",
        "--max-wallclock-seconds", "7200",
        "--restart-buffer-seconds", "900",
        "--checkpoint-format", "zarr",
        "--seed", "123",
        "--forcing-update-days", "2.5",
        "--solar-s0", "1362.5",
        "--tau-equator", "8.1",
        "--tau-pole", "2.2",
        "--unfused-radiation",
        "--rrtmgp-gpoint-batch-size", "16",
        "--volcanic-aerosol-lw",
        "--t-ice-k", str(constants.T_freeze_ocean + 0.25),
        "--albedo-ice", "0.7",
        "--albedo-ocean", "0.08",
        "--sfc-emissivity", "0.96",
        "--emissivity-ice", "0.94",
        "--emissivity-land", "0.92",
        "--k-bl-max-per-day", "1.5",
        "--k-free-per-day", "0.2",
        "--aerosol-forcing", "external",
        "--aerosol-file", "/dummy/aero.nc",   # external forcing requires a file
        "--microphysics", "morrison",
        "--nc-from-aerosol",
        "--a-h-scale", "0.25",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    # a_h_scale is the SECOND-ORDER Laplacian viscosity multiplier. It is not
    # scale-selective (damps as k^2) so it reaches the baroclinic eddies that
    # drive the midlatitude jet; component_factory records "crushing the
    # midlatitude eddy-driven jets" at 16x the default. It was a DycoreConfig
    # field with no CLI flag until 2026-07-31.
    assert cfg.dycore.a_h_scale == 0.25
    assert cfg.dycore.hyperdiff_scale == 1.25
    assert cfg.dycore.div_damp_scale == 0.75
    assert cfg.dycore.conservation_fixer is False
    assert cfg.dycore.fix_mass is False
    assert cfg.output.max_wallclock_seconds == 7200
    assert cfg.output.restart_buffer_seconds == 900
    assert cfg.output.checkpoint_format == "zarr"
    assert cfg.seed == 123
    assert cfg.forcing_update_days == 2.5
    assert cfg.S_0 == 1362.5
    assert cfg.tau_equator == 8.1
    assert cfg.tau_pole == 2.2
    assert cfg.unfused_radiation is True
    assert cfg.rrtmgp_gpoint_batch_size == 16
    assert cfg.volcanic_aerosol_lw is True
    assert cfg.T_ice == constants.T_freeze_ocean + 0.25
    assert cfg.albedo_ice == 0.7
    assert cfg.albedo_ocean == 0.08
    assert cfg.sfc_emissivity == 0.96
    assert cfg.emissivity_ice == 0.94
    assert cfg.emissivity_land == 0.92
    assert cfg.k_BL_max_per_day == 1.5
    assert cfg.k_free_per_day == 0.2
    assert cfg.nc_from_aerosol is True
    cfg.validate_strict()


def test_tuned_slab_knobs_flow_to_config():
    """The tuned air-sea + cloud knobs (mirroring run_coupled) round-trip into
    ExperimentConfig so AMIP can run with the tuned slab parameters; the defaults
    keep the prior AMIP behaviour (constant / 0 / None / off)."""
    parser = build_arg_parser()
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.surface_bulk_scheme == "constant"
    # None = scheme-native gustiness (coare3: 600 m AeroBulk default, others
    # off).  With the default "constant" scheme this is still off.
    assert d.surface_gustiness_zi is None
    assert d.cloud_q_c_diagnostic is None
    assert d.cloud_rh_crit is None
    assert d.convective_cloud is False

    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--surface-bulk-scheme", "coare3",
        "--gustiness-zi", "300",
        "--q-c-diagnostic", "3e-4",
        "--rh-crit", "0.8",
        "--convective-cloud",
    ]), parser))
    assert c.surface_bulk_scheme == "coare3"
    assert c.surface_gustiness_zi == 300.0
    assert c.cloud_q_c_diagnostic == pytest.approx(3e-4)
    assert c.cloud_rh_crit == 0.8
    assert c.convective_cloud is True


def test_aimip_classical_checkpoint_flag():
    """--aimip-classical-checkpoint round-trips (default None); the trained-param
    injection itself is validated end-to-end by the AMIP run."""
    parser = build_arg_parser()
    assert parser.parse_args(["--dataset", "analytical"]).aimip_classical_checkpoint is None
    a = parser.parse_args(["--dataset", "analytical",
                           "--aimip-classical-checkpoint", "x/epoch_0019.eqx"])
    assert a.aimip_classical_checkpoint == "x/epoch_0019.eqx"


def _serialise_aimip_defaults(tmp_path):
    """Write a default AIMIPClassicalParams checkpoint for the override tests,
    with the knob-range record the loader requires (as the trainers write it)."""
    import equinox as eqx
    from legoesm.ml.checkpoint_io import write_knob_record
    from legoesm.training.aimip_params import AIMIPClassicalParams

    ckpt = tmp_path / "epoch_defaults.eqx"
    params = AIMIPClassicalParams.from_defaults()
    eqx.tree_serialise_leaves(str(ckpt), params)
    write_knob_record(params, ckpt)
    return str(ckpt)


def test_aimip_classical_overrides_force_sundqvist_microphysics(tmp_path):
    """The AIMIP-classical override forces the trained scheme set AND turns on
    sundqvist microphysics when none was requested — without a precip sink,
    tiedtke detrains condensate into q_c with no removal (CWV water trap)."""
    ckpt = _serialise_aimip_defaults(tmp_path)
    parser = build_arg_parser()
    # explicit --microphysics none is the water-trap case the override repairs
    # (the CLI default is now sundqvist under the full-physics policy)
    args = parser.parse_args(["--dataset", "analytical", "--microphysics", "none",
                              "--aimip-classical-checkpoint", ckpt])
    assert args.microphysics == "none"
    out = _apply_aimip_classical_overrides(args)
    # the full classical scheme set is forced on...
    assert out.convection == "tiedtke"
    assert out.turbulence == "louis"
    assert out.gravity_wave_drag == "mcfarlane"
    assert out.clouds == "xu_randall"
    # ...and microphysics is promoted none -> sundqvist (closes the budget)
    assert out.microphysics == "sundqvist"
    assert out._aimip_params is not None
    # the trained sundqvist leaves build a real config
    sq = out._aimip_params.to_sundqvist_config()
    assert float(sq.auto_rate) > 0.0
    # the forcing reaches the BUILT ExperimentConfig — this is the field every
    # physics builder (incl. the MPAS/spectral run()-time rebuild) reads, so the
    # water sink closes on every backend even if the trained leaves only inject
    # onto the finite-volume PhysicsPipeline.
    parser2 = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(out, parser2))
    assert cfg.microphysics == "sundqvist"


# --- full-physics policy: AMIP must never run a parameterization slot 'none' ---

def test_amip_default_physics_all_active():
    """The DEFAULT AMIP config has every parameterization active (no 'none') —
    convection/microphysics/turbulence/gravity_wave_drag/clouds + radiation."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    for slot in ("convection", "microphysics", "turbulence",
                 "gravity_wave_drag"):
        assert getattr(cfg, slot) != "none", f"{slot} defaulted to none"
    assert cfg.cloud_scheme != "none"   # config field for the --clouds arg
    assert cfg.radiation in ("gray", "rrtmg", "rrtmgp")  # never none


def test_amip_default_passes_full_physics_guard():
    """The default args satisfy the guard (no SystemExit)."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    _require_full_physics_for_amip(args, parser)   # no raise


def test_amip_rejects_disabled_physics_slot():
    """A 'none' slot without an escape flag fails LOUDLY (SystemExit), and the
    message names the offending slot."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--microphysics", "none"])
    with pytest.raises(SystemExit):
        _require_full_physics_for_amip(args, parser)
    # also catches turbulence / gwd / clouds / convection
    for slot, flag in [("turbulence", "--turbulence"),
                       ("gravity_wave_drag", "--gravity-wave-drag"),
                       ("clouds", "--clouds"), ("convection", "--convection")]:
        a = parser.parse_args(["--dataset", "analytical", flag, "none"])
        with pytest.raises(SystemExit):
            _require_full_physics_for_amip(a, parser)


def test_amip_allow_disabled_physics_escape():
    """--allow-disabled-physics permits a 'none' slot (idealized/dry run)."""
    parser = build_arg_parser()
    assert parser.parse_args(
        ["--dataset", "analytical"]).allow_disabled_physics is False
    args = parser.parse_args(["--dataset", "analytical", "--microphysics", "none",
                              "--allow-disabled-physics"])
    _require_full_physics_for_amip(args, parser)   # no raise


def _all_none_args(parser, *extra):
    return parser.parse_args(
        ["--dataset", "analytical", "--convection", "none", "--microphysics",
         "none", "--turbulence", "none", "--gravity-wave-drag", "none",
         "--clouds", "none", *extra])


def test_amip_held_suarez_fully_dry_exempt():
    """A fully-dry Held-Suarez run bypasses the guard without the escape flag."""
    parser = build_arg_parser()
    _require_full_physics_for_amip(_all_none_args(parser, "--held-suarez-forcing"),
                                   parser)         # no raise


def test_amip_spmd_alone_not_exempt():
    """--enable-latlon-spmd is NOT exempt on its own: an all-param-'none' SPMD run
    still leaves radiation active (the SPMD driver rejects it), so it must go
    through Held-Suarez or --allow-disabled-physics.  Bare SPMD -> SystemExit;
    Held-Suarez SPMD and --allow-disabled-physics SPMD both pass."""
    parser = build_arg_parser()
    bare = _all_none_args(parser, "--grid-type", "latlon", "--enable-latlon-spmd")
    with pytest.raises(SystemExit):
        _require_full_physics_for_amip(bare, parser)
    hs_spmd = _all_none_args(parser, "--grid-type", "latlon",
                             "--enable-latlon-spmd", "--held-suarez-forcing")
    _require_full_physics_for_amip(hs_spmd, parser)        # no raise
    allowed = _all_none_args(parser, "--grid-type", "latlon",
                             "--enable-latlon-spmd", "--allow-disabled-physics")
    _require_full_physics_for_amip(allowed, parser)        # no raise


def test_amip_mixed_held_suarez_partial_none_still_rejected():
    """Held-Suarez exempts only a FULLY-dry stack — HS with microphysics='none'
    but default tiedtke convection / xu_randall clouds is the dangerous mixed
    case (tiedtke condensate with no precip sink) and must still fail."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--microphysics", "none",
                              "--held-suarez-forcing"])
    # convection/turbulence/gwd/clouds stay at their active defaults -> mixed
    with pytest.raises(SystemExit):
        _require_full_physics_for_amip(args, parser)


def test_aimip_classical_overrides_explicit_sundqvist_keeps_trained(tmp_path):
    """Passing --microphysics sundqvist explicitly keeps sundqvist and still
    carries the trained params (the injection gate fires on resolved scheme)."""
    ckpt = _serialise_aimip_defaults(tmp_path)
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical",
                              "--microphysics", "sundqvist",
                              "--aimip-classical-checkpoint", ckpt])
    out = _apply_aimip_classical_overrides(args)
    assert out.microphysics == "sundqvist"
    assert out._aimip_params is not None


def test_aimip_classical_overrides_warn_mpas_backend(tmp_path, capsys):
    """On the SUPPORTED MPAS backend (voronoi grid + --discretization mpas) the
    schemes are still forced on (water sink closes via config.microphysics) but
    a loud warning fires that the trained leaves only apply on the FV path."""
    ckpt = _serialise_aimip_defaults(tmp_path)
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--grid-type", "voronoi",
                              "--discretization", "mpas",
                              "--aimip-classical-checkpoint", ckpt])
    out = _apply_aimip_classical_overrides(args)
    assert out.microphysics == "sundqvist"   # water sink still closes
    assert out.convection == "tiedtke"
    assert "WARNING" in capsys.readouterr().out


def test_aimip_classical_overrides_spectral_refused(tmp_path):
    """Spectral refuses tiedtke (profile-prognostic carry not threaded, #405) so
    it would crash deep in setup before the microphysics sink runs — the override
    fails early with a clear SystemExit instead of an honest-looking warning."""
    ckpt = _serialise_aimip_defaults(tmp_path)
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical",
                              "--discretization", "spectral",
                              "--aimip-classical-checkpoint", ckpt])
    with pytest.raises(SystemExit, match="AIMIP-classical forces tiedtke"):
        _apply_aimip_classical_overrides(args)


def test_aimip_classical_overrides_respect_explicit_microphysics(tmp_path):
    """An explicit prognostic microphysics (morrison) is NOT overridden to
    sundqvist — the user's choice wins and its config is left for the pipeline
    (the trained sundqvist leaves only apply to sundqvist)."""
    ckpt = _serialise_aimip_defaults(tmp_path)
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical",
                              "--microphysics", "morrison",
                              "--aimip-classical-checkpoint", ckpt])
    out = _apply_aimip_classical_overrides(args)
    assert out.microphysics == "morrison"
    assert out.convection == "tiedtke"


def test_aimip_classical_overrides_noop_without_flag():
    """No checkpoint -> no scheme forcing; scheme fields are left untouched."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    # snapshot the VALUES before the call (out is args, so comparing references
    # post-call would be vacuous): immutable-string snapshots prove no mutation.
    before = (args.convection, args.turbulence, args.gravity_wave_drag,
              args.clouds, args.microphysics)
    out = _apply_aimip_classical_overrides(args)
    assert out._aimip_params is None
    assert (out.convection, out.turbulence, out.gravity_wave_drag,
            out.clouds, out.microphysics) == before


def test_max_wallclock_seconds_threads_to_config():
    """--max-wallclock-seconds must wire into OutputConfig.max_wallclock_seconds."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--max-wallclock-seconds", "41400",
        "--checkpoint-days", "30",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.output.max_wallclock_seconds == 41400.0
    assert cfg.output.checkpoint_days == 30


def test_slurm_ntasks_1_does_not_trigger_distributed(monkeypatch):
    """SLURM_NTASKS=1 (set in every sbatch job) must NOT set distributed=True.
    Regression guard: prior bug made all single-task GPU sbatch jobs enter the
    MPI path and crash on SingleRankLayout.ownership."""
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
    monkeypatch.delenv("PMI_SIZE", raising=False)
    monkeypatch.delenv("MPI_LOCALNRANKS", raising=False)
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    assert not args.distributed, "SLURM_NTASKS=1 must not trigger distributed mode"


def test_slurm_ntasks_4_triggers_distributed(monkeypatch):
    """SLURM_NTASKS>1 (real multi-task MPI job) MUST set distributed=True."""
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
    monkeypatch.delenv("PMI_SIZE", raising=False)
    monkeypatch.delenv("MPI_LOCALNRANKS", raising=False)
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    assert args.distributed, "SLURM_NTASKS=4 must trigger distributed mode"


# ---------------------------------------------------------------------------
# G4a: _print_forcing_activity summary
# ---------------------------------------------------------------------------

def _capture_forcing_activity(extra_args: list[str]) -> str:
    """Parse args, run _print_forcing_activity, return captured stdout."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"] + extra_args)
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        _print_forcing_activity(args)
    finally:
        sys.stdout = old
    return buf.getvalue()


def test_forcing_activity_all_channels_active_rrtmg():
    """All external forcing channels should print ACTIVE with rrtmg."""
    out = _capture_forcing_activity([
        "--radiation", "rrtmg",
        "--ghg-forcing", "external", "--ghg-file", "/tmp/ghg.nc",
        "--ozone-forcing", "external", "--ozone-file", "/tmp/o3.nc",
        "--aerosol-forcing", "external", "--aerosol-file", "/tmp/aer.nc",
        "--volcanic-aerosol-file", "/tmp/vol.nc",
        "--solar-source", "file", "--solar-file", "/tmp/solar.nc",
    ])
    assert "SST/SIC" in out and "ACTIVE" in out
    # Each radiation-gated channel should be ACTIVE
    assert out.count("ACTIVE") >= 4
    assert "inert" not in out


def test_forcing_activity_gray_marks_channels_inert():
    """With gray radiation, GHG/ozone/aerosol channels must be inert."""
    out = _capture_forcing_activity([
        "--radiation", "gray",
        "--ghg-forcing", "external", "--ghg-file", "/tmp/ghg.nc",
        "--ozone-forcing", "external", "--ozone-file", "/tmp/o3.nc",
    ])
    # GHG and ozone are radiation-gated → inert under gray
    assert "inert" in out or "gray radiation" in out


def test_forcing_activity_solar_constant_label():
    """Default solar (constant) should be labeled as constant, not ACTIVE file."""
    out = _capture_forcing_activity(["--radiation", "rrtmg"])
    assert "constant S_0" in out or "constant" in out


def test_slab_land_active_flag_threads_to_config():
    """--slab-land-active must reach ExperimentConfig.slab_land_active."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--slab-land-active"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.slab_land_active is True


def test_slab_land_active_default_is_false():
    """slab_land_active must default to False (passive land is the safe default)."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.slab_land_active is False


def test_gustiness_zi_threads_to_config():
    """--gustiness-zi and --surface-bulk-scheme must reach ExperimentConfig."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--surface-bulk-scheme", "coare3",
        "--gustiness-zi", "300",
        "--turbulence", "holtslag_boville",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.surface_bulk_scheme == "coare3"
    assert cfg.surface_gustiness_zi == 300.0


@pytest.mark.parametrize("value", ["3e-4", "1e-5"])
def test_q_c_diagnostic_threads_to_config(value: str):
    """--q-c-diagnostic must reach ExperimentConfig.cloud_q_c_diagnostic.

    ``1e-5`` is the sub-production condensate-floor rung the AMIP campaign needs
    to test coupled: it exercises the whole CLI route (parse -> postprocess ->
    build -> validate_strict), not just the bound tuple.
    """
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--q-c-diagnostic", value,
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.cloud_q_c_diagnostic == pytest.approx(float(value))
    cfg.validate_strict()


def test_gustiness_defaults_scheme_native():
    """--gustiness-zi unset = None = scheme-native (AeroBulk parity): off for
    the default "constant" scheme, 600 m built-in for coare3; explicit 0
    forces off.  cloud_q_c_diagnostic stays None = CloudConfig default."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.surface_gustiness_zi is None
    assert cfg.cloud_q_c_diagnostic is None
    args0 = parser.parse_args(["--dataset", "analytical", "--gustiness-zi", "0"])
    cfg0 = build_config_from_args(_postprocess_args(args0, parser))
    assert cfg0.surface_gustiness_zi == 0.0


def test_bulk_thermo_convention_flag_flows_to_config():
    """--bulk-thermo-convention must reach
    ExperimentConfig.surface_thermo_convention (#762): default "legoesm"
    (constant L_v / dry c_pd, byte-identical); "aerobulk" = NEMO/AeroBulk
    parity, and passes the validate_strict membership check."""
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.surface_thermo_convention == "legoesm"

    args = parser.parse_args([
        "--dataset", "analytical",
        "--surface-bulk-scheme", "coare3",
        "--turbulence", "holtslag_boville",
        "--bulk-thermo-convention", "aerobulk",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.surface_thermo_convention == "aerobulk"
    cfg.validate_strict()


def test_cloud_tuning_flags_thread_to_config():
    """--rh-crit / --cloud-conv-cloud-max reach ExperimentConfig and pass
    strict validation within their bounds."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--rh-crit", "0.83",
        "--cloud-conv-cloud-max", "0.25",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.cloud_rh_crit == pytest.approx(0.83)
    assert cfg.cloud_conv_cloud_max == pytest.approx(0.25)
    assert cfg.validate_strict() is None


def test_cloud_tuning_flags_default_none():
    """Unset cloud-tuning knobs stay None (scheme defaults, byte-identical)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.cloud_rh_crit is None
    assert cfg.cloud_conv_cloud_max is None


def test_rh_crit_out_of_bounds_rejected():
    """An rh_crit outside (0.5, 0.99) must fail strict validation."""
    parser = build_arg_parser()
    args = _postprocess_args(
        parser.parse_args(["--dataset", "analytical", "--rh-crit", "1.5"]), parser)
    cfg = build_config_from_args(args)
    with pytest.raises((ValueError, AssertionError)):
        cfg.validate_strict()


def test_conv_cloud_condensate_flag_resolves_to_cloudconfig():
    """--conv-cloud-condensate round-trips into ExperimentConfig and resolves
    onto the hot-loop anvil CloudConfig.conv_cloud_condensate; unset leaves the
    scheme default (1.5e-4) => byte-identical anvil optics."""
    from legoesm.atmosphere.physics.clouds.config import (
        CloudConfig,
        build_cloud_config,
    )
    parser = build_arg_parser()
    # Explicit flag => ExperimentConfig scalar => resolved (hot-loop) CloudConfig.
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--conv-cloud-condensate", "3e-5",
    ]), parser)
    cfg = build_config_from_args(args)
    assert cfg.cloud_conv_cloud_condensate == pytest.approx(3e-5)
    assert cfg.validate_strict() is None
    resolved = build_cloud_config(
        cfg.cloud_scheme,
        conv_cloud_condensate=cfg.cloud_conv_cloud_condensate)
    assert resolved.conv_cloud_condensate == pytest.approx(3e-5)
    # Unset => None scalar => CloudConfig keeps its default anvil condensate.
    cfg_def = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_def.cloud_conv_cloud_condensate is None
    resolved_def = build_cloud_config(
        cfg_def.cloud_scheme,
        conv_cloud_condensate=cfg_def.cloud_conv_cloud_condensate)
    default_condensate = CloudConfig._field_defaults["conv_cloud_condensate"]
    assert default_condensate == pytest.approx(1.5e-4)  # documented anvil default
    assert resolved_def.conv_cloud_condensate == pytest.approx(default_condensate)


def test_conv_cloud_condensate_out_of_bounds_rejected():
    """A conv_cloud_condensate outside (1e-5, 1e-3) must fail strict validation."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--conv-cloud-condensate", "1e-2",
    ]), parser)
    cfg = build_config_from_args(args)
    with pytest.raises((ValueError, AssertionError)):
        cfg.validate_strict()


def test_subgrid_autoconv_flag_threads_to_config():
    """--subgrid-autoconv round-trips into ExperimentConfig (#613)."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--microphysics", "morrison",
        "--subgrid-autoconv",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.subgrid_autoconversion is True
    assert cfg.microphysics == "morrison"


def test_subgrid_autoconv_defaults_off():
    """Sub-grid warm-rain closure is opt-in (byte-identical legacy default)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.subgrid_autoconversion is False


def test_convective_cloud_flag_threads_to_config():
    """--convective-cloud round-trips into ExperimentConfig (parity with the
    CMIP slab config config/cmip/cmip_ocean_slab.yaml)."""
    parser = build_arg_parser()
    args = _postprocess_args(
        parser.parse_args(["--dataset", "analytical", "--convective-cloud"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.convective_cloud is True


def test_convective_cloud_defaults_off():
    """Convective cloud cover is opt-in (byte-identical legacy default)."""
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.convective_cloud is False


# --- --config YAML loader (authoritative AMIP production config) --------------

def _repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]


# Machine-path flags the YAML deliberately omits (supplied at runtime); dummy
# values are fine — config construction does not stat the paths.
_AMIP_DUMMY_PATHS = [
    "--ic-path", "/dummy/era5.zarr", "--forcing-path", "/dummy/sst.nc",
    "--sic-path", "/dummy/sic.nc", "--solar-file", "/dummy/solar.nc",
    "--ozone-file", "/dummy/o3.nc", "--ghg-file", "/dummy/ghg.nc",
    "--aerosol-file", "/dummy/aero.nc", "--volcanic-aerosol-file", "/dummy/volc.nc",
    "--topography", "/dummy/etopo.nc", "--days", "10", "--output", "/dummy/out",
]


def _amip_config_yamls():
    """Every shipped config/amip/*.yaml — so a typo'd key in ANY of them (not just
    amip_production) is caught, incl. amip_sota.yaml and future configs."""
    return sorted((_repo_root() / "config" / "amip").glob("*.yaml"))


@pytest.mark.parametrize("cfg_file", _amip_config_yamls(),
                         ids=lambda p: p.name)
def test_config_yaml_loads_all_keys_are_valid_dests(cfg_file):
    """Every key in each shipped AMIP config is a real run_amip dest — a typo'd /
    dropped override is a hard error (dispatch-hardening)."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    defaults = load_yaml_config(str(cfg_file), parser)  # raises on unknown key
    assert defaults  # non-empty
    valid_dests = {a.dest for a in parser._actions}
    assert set(defaults).issubset(valid_dests)


# Decks that do NOT pass validate_strict (none is a production deck): name -> why.
# Asserted to raise, so a fix (or a new error class) flips the test.
_STRICT_FAILING_DECKS = {
    "amip_land_calibrated.yaml":
        "land overlay, not a standalone deck: no grid, so it lands on the default lane",
    "amip_campaign_mpas.yaml":
        "campaign deck: land_update_seconds/land_calibrated_physics without multilayer land",
    "amip_aug13_control.yaml":
        "rerun of the 13 Aug campaign reference; inherits amip_campaign_mpas.yaml's errors",
    "amip_land_v6.yaml":
        "land overlay, not a standalone deck: no grid, so multilayer land lands off the column loop",
    "amip_sota.yaml":
        "historical cdgrid deck (user 2026-11-11): multilayer land off the column loop",
}


@pytest.mark.parametrize("cfg_file", _amip_config_yamls(), ids=lambda p: p.name)
def test_config_yaml_builds_and_validates_strict(cfg_file, tmp_path):
    """Every shipped AMIP deck builds the way run_amip.main() builds it and
    passes validate_strict, so a deck the run would refuse cannot ship.  The
    config/cmip decks are run_coupled decks whose ExperimentConfig is built
    inline in run_coupled.main(); their keys are checked in
    test_run_coupled_config_yaml."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import _resolve_land_model
    parser = build_arg_parser()
    keys = load_yaml_config(str(cfg_file), parser)
    parser.set_defaults(**keys, _config_keys=frozenset(keys))
    argv = _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc",
                                "--land-mask-file", "/dummy/lsm.nc"]
    if keys.get("tofd_beljaars"):
        # Like the other machine-path overrides above, stage a synthetic input
        # for this config smoke test. Keep strict checksum/data validation on;
        # the canonical shared asset is validated by the offline staging lane.
        import hashlib
        import xarray as xr
        from legoesm.grids.topography import TOFD_SGH30_METHOD
        asset = tmp_path / "sgh30.nc"
        xr.Dataset({
            "SGH30": (("nCells",), [10.], {"units": "m"}),
            "cell_id": (("nCells",), [0]),
            "latCell": (("nCells",), [0.]),
            "lonCell": (("nCells",), [0.]),
        }, attrs={"remap_method": TOFD_SGH30_METHOD}).to_netcdf(asset)
        argv += ["--tofd-sgh30-file", str(asset), "--tofd-sgh30-sha256",
                 hashlib.sha256(asset.read_bytes()).hexdigest()]
    args = parser.parse_args(argv)
    _resolve_land_model(args, parser, argv)
    cfg = build_config_from_args(_postprocess_args(args, parser, argv))
    if cfg_file.name == "amip_icon_tb.yaml":
        from math import pi, sqrt

        import numpy as np

        from legoesm import constants
        from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
        from legoesm.atmosphere.physics.convection.config import BechtoldConfig
        from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
        from legoesm.atmosphere.physics.radiation.config import RadiationConfig
        from legoesm.driver.model_driver import _standalone_cloud_config
        from legoesm.driver.physics_pipeline import (
            _resolve_convection,
            _resolve_microphysics,
            convection_config_for,
            turbulence_config_for,
        )

        cfg.validate_strict()
        assert cfg.microphysics == "morrison"
        assert (cfg.grid.grid_type, cfg.grid.resolution) == ("mpas", 6)
        n_cells = 10 * 4 ** cfg.grid.resolution + 2
        expected_dx = sqrt(4 * pi * constants.R_earth ** 2 / n_cells)
        assert cfg.bechtold_dx_m == pytest.approx(expected_dx, rel=1e-9)
        assert _resolve_convection(cfg)[1] == BechtoldConfig(
            use_ifs_ascent=True, ifs_variant="icon", dx_m=cfg.bechtold_dx_m)
        production = load_yaml_config(str(cfg_file.with_name("amip_production.yaml")), parser)
        changed = {name for name in keys.keys() | production.keys()
                   if keys.get(name) != production.get(name)}
        assert changed == {
            "convection", "bechtold_use_ifs_ascent", "bechtold_ifs_variant", "bechtold_dx_m",
            "zm_c0_lnd", "zm_c0_ocn", "zm_ke", "zm_dmpdz", "zm_tau", "zm_capelmt",
            "zm_detrain_phase_width_K", "zm_detrain_number_width_kgkg_s",
            "zm_trigger_width_J_kg",
        }
        # The MPAS driver uses the combined bridge. Its Morrison factory
        # checks that kk2000_cam6 has a CLUBB liquid-partition variance source.
        physics = PhysicsConfig(
            convection=convection_config_for(cfg),
            turbulence=turbulence_config_for(cfg),
            microphysics=MicrophysicsConfig(
                scheme=cfg.microphysics, morrison=_resolve_microphysics(cfg)[1]),
            radiation=RadiationConfig(cloud_config=_standalone_cloud_config(
                cfg, cfg.cloud_scheme, allow_convective_cloud=True)),
        )
        assert callable(make_physics(
            physics, model_type="mpas", dt=cfg.dycore.dt,
            cld_macmic_num_steps=cfg.cld_macmic_num_steps,
            icon_mtnmask=np.zeros(n_cells)))
    elif cfg_file.name in _STRICT_FAILING_DECKS:
        with pytest.raises(ValueError, match="Invalid ExperimentConfig"):
            cfg.validate_strict()
    else:
        cfg.validate_strict()


@pytest.mark.parametrize("scheme", ("icon_cloudice", "icon_cloudice2mom"))
def test_icon_cloudice_deck_and_cli(scheme):
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import _resolve_land_model

    parser = build_arg_parser()
    argv = ["--dataset", "analytical", "--microphysics", scheme,
            "--grid-type", "mpas", "--discretization", "mpas"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(argv), parser, argv))
    cfg.validate_strict()
    assert cfg.microphysics == scheme

    deck = _repo_root() / "config" / "icon_port" / f"amip_{scheme}.yaml"
    rows = load_yaml_config(str(deck), parser)
    base = load_yaml_config(str(_repo_root() / "config" / "amip" / "amip_ifs49r1.yaml"), parser)
    assert rows == dict(base, microphysics=scheme, clouds="sundqvist",
                        bechtold_use_ifs_ascent=False)
    parser.set_defaults(**rows, _config_keys=frozenset(rows))
    argv = _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc",
                               "--land-mask-file", "/dummy/lsm.nc"]
    args = parser.parse_args(argv)
    _resolve_land_model(args, parser, argv)
    cfg = build_config_from_args(_postprocess_args(args, parser, argv))
    cfg.validate_strict()
    assert cfg.microphysics == scheme


def test_amip_sota_config_builds_valid_experiment_config():
    """config/amip/amip_sota.yaml (SOTA: multilayer land + conv-cloud-off)
    builds a valid ExperimentConfig — the SOTA knobs are consistent (e.g.
    multilayer land waives the slab-bucket requirement for stomata; morrison +
    external aerosol stay on as the aerosol_ccn prereqs)."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    cfg_file = _repo_root() / "config" / "amip" / "amip_sota.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(cfg_file), parser))
    args = _postprocess_args(parser.parse_args(
        _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc",
                             "--land-mask-file", "/dummy/lsm.nc"]), parser)
    cfg = build_config_from_args(args)
    # historical (user 2026-11-11): full physics off the column loop is refused
    with pytest.raises(ValueError, match="ml_pipeline=True"):
        cfg.validate_strict()
    assert cfg.use_multilayer_land is True
    # aerosol_ccn is DISABLED in the shipped SOTA config (#745): as wired the
    # indirect effect is ~15x too strong (-24 W/m^2 vs IPCC -1 to -1.7); it
    # returns after the Twomey/lifetime split + autoconv calibration (#730).
    # The prereqs (morrison + external aerosol forcing) stay on.
    assert cfg.nc_from_aerosol is False
    assert cfg.microphysics == "morrison"
    assert cfg.aerosol_forcing == "external"
    assert cfg.convective_cloud is False
    assert cfg.convection == "sbm"


@pytest.mark.parametrize("deck", ["amip_sota.yaml", "amip_realism_c12.yaml"])
def test_historical_cube_decks_select_duo_and_refuse_legacy_setup(deck):
    """Historical decks select duo and fail rather than run legacy physics."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(
        str(_repo_root() / "config" / "amip" / deck), parser))
    args = _postprocess_args(parser.parse_args(
        _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc",
                             "--land-mask-file", "/dummy/lsm.nc"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.grid.grid_type == "cubed_sphere"
    assert cfg.dycore.model_type == "hydrostatic"
    assert cfg.dycore.discretization == "fv3_duo"
    assert cfg.ensemble_size in (None, 1) and not cfg.distributed
    assert cfg.dycore.persistent_dgrid is True
    from legoesm.driver.component_factory import create_atmosphere_dycore
    with pytest.raises(ValueError, match="fv3_duo"):
        create_atmosphere_dycore(cfg, None, None)


def test_config_yaml_round_trips_authoritative_values():
    """`run_amip.py --config config/amip/amip_production.yaml` reproduces the
    production AMIP parametrization.

    Re-baselined 2026-09-23 (user decision): the production atmospheric physics
    suite is CAM6 -- the CAM 32-level hybrid table, CLUBB cloud fraction,
    the Zhang-McFarlane convection port, orographic-only gravity waves, the
    CESM Large-Yeager surface fluxes and the 1800 s physics step with three
    macro/micro sub-steps.  The outgoing Sundqvist/L36 deck is asserted
    separately below so both remain pinned.

    The grid keys are recipe-sensitive together, so a change here is a
    stability A/B, not an edit."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    cfg_file = _repo_root() / "config" / "amip" / "amip_production.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(cfg_file), parser))
    args = _postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser)
    # resolution/nlev/discretization are CLI dests baked into cfg.grid, so
    # assert them at the args level the YAML controls.
    assert args.resolution == 6
    assert args.nlev == 32                 # CAM6 L32 hybrid table
    assert args.vertical_coord == "cam_l32"
    assert args.discretization == "mpas"
    # The deck spells the mesh "voronoi"; the parser normalises the family's
    # spellings to one name, so assert the resolved value the run uses.
    assert args.grid_type == "mpas"
    assert args.dt == 112.5
    cfg = build_config_from_args(args)
    assert cfg.convection == "zhang_mcfarlane"   # CAM6 zm_conv port
    # CAM6 f09 L32 (non-WACCM) runs OROGRAPHIC drag only: build-namelist sets
    # use_gw_front and use_gw_convect_dp false below 60 levels.
    assert cfg.gravity_wave_drag == "mcfarlane"
    assert cfg.microphysics == "morrison"        # MG2 port is run 2
    assert cfg.cloud_scheme == "cam6_clubb"
    assert cfg.use_clubb_cloud_fraction is True
    assert cfg.radiation == "rrtmg"              # rrtmgp builder alias
    assert cfg.turbulence == "clubb"
    assert cfg.clubb_prognostic is True
    assert cfg.surface_bulk_scheme == "large_yeager_cesm"
    # CAM6 cadence: physics every 1800 s, radiation hourly, CLUBB+micro
    # sub-cycled three times at 600 s inside each physics step.
    assert args.physics_update_steps == 16
    assert args.rad_update_steps == 32
    assert args.cld_macmic_num_steps == 3
    # No tiled surface on this lane -- the tiled port is open work.
    assert cfg.surface_tiled is False
    assert cfg.start_year == 1979
    # convective_cloud is a real scientific lever, not boilerplate: it was
    # flipped OFF on 2026-08-22 because the tropical-rain runs that reproduced
    # observed ocean rain all ran with it off.  cam6_clubb refuses it anyway
    # (deepcu is CAM6's own deep-convective cloud term), so it stays pinned.
    assert cfg.convective_cloud is False
    # surface_gustiness_zi removed 2026-10-19 (user): inert on large_yeager_cesm
    # (CESM gust_fac = 0); the coastal ocean-surface flux is on (#1320).
    assert cfg.surface_gustiness_zi is None
    assert cfg.ocean_flux_on_ocean_surface is True
    assert cfg.sea_ice_flux_split is True        # #2573, user 2026-11-19
    # No convective_precip_efficiency row: ZM has no precip-efficiency field,
    # so the 0.8 the deck carried was read by nothing (oracle audit 2026-10-18).
    assert cfg.convective_precip_efficiency is None
    # User table 2026-09-24, "production now, matches CAM6", three rows set
    # EXPLICITLY so nothing rests on a code default (the defaults are the
    # opposite of all three): the closure's liquid handed to cloud water; the
    # post-step supersaturation drain off (CAM clubb_do_liqsupersat=.false.);
    # and the drain's ice-curve blend off.  Plus the two floors the partition's
    # own guard forces to zero.  Pinned THROUGH the driver on every config the
    # lever reaches, because a row that lands on ExperimentConfig but not on
    # the nested scheme config would report success while changing nothing.
    assert cfg.clubb_liquid_partition is True
    assert cfg.hard_saturation_adjustment is False
    assert cfg.hard_sat_ice_curve is False
    assert cfg.cloud_q_c_diagnostic == 0.0
    assert cfg.cloud_conv_cloud_condensate == 0.0
    from legoesm.driver.physics_pipeline import (
        _resolve_microphysics, turbulence_config_for,
    )
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )
    assert materialize_sub_config(
        turbulence_config_for(cfg)).liquid_partition is True
    assert _resolve_microphysics(cfg)[1].liquid_from_closure is True
    # User decision 2026-09-25 (run 4): NO in-cloud inhomogeneity thinning,
    # matching CAM6 whose RRTMG applies no such factor.  "constant" with
    # factor 1.0 is the no-thinning path.  Pinned on the RESOLVED cloud
    # config and on its EFFECT: the liquid path handed to radiation equals
    # the raw grid-mean path, which two_region (the old row) would thin.
    assert cfg.cloud_optics_inhomogeneity == "constant"
    assert cfg.cloud_inhomogeneity_factor == 1.0
    # CAM6 McICA (user decision 2026-09-25): one sampled subcolumn per g-point.
    assert cfg.cloud_vertical_overlap_optics == "mcica"
    _assert_optics_thinning(cfg, thinned=False)


def _assert_optics_thinning(cfg, *, thinned: bool):
    """Build the lane's cloud config from ``cfg`` and measure the thinning.

    A saturated, cloudy, warm column: with no inhomogeneity factor the liquid
    water path handed to radiation is EXACTLY ``q_c * dp / g``.  two_region
    thins per subcolumn cell in the radiation lane, so here it must leave the
    path raw and REFUSE a caller that does not apply that scaling.  Asserting
    the effect, not the field, is what makes the production pin non-vacuous
    against a renamed or ignored selector.
    """
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.clouds.cloud_fraction import (
        compute_cloud_properties,
    )
    # The MPAS lane's own builder (model_driver._run_column), so the pin reads
    # the config the run would radiate with, not the YAML.
    from legoesm.driver.model_driver import _standalone_cloud_config
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.atmosphere.physics.turbulence.integration import (
        resolved_clubb_config,
    )
    cloud_cfg = _standalone_cloud_config(
        cfg, cfg.cloud_scheme, allow_convective_cloud=True)
    assert cloud_cfg.cloud_partial_coverage_optics == "none"
    T = jnp.full((1, 4), 285.0)
    p_full = jnp.array([[70000.0, 80000.0, 90000.0, 95000.0]])
    dp = jnp.full((1, 4), 5000.0)
    q_v = jnp.full((1, 4), 8.0e-3)
    q_c = jnp.full((1, 4), 4.0e-4)
    p_half = jnp.array([[65000.0, 75000.0, 85000.0, 92500.0, 97500.0]])
    def props(**kw):
        return compute_cloud_properties(
            T=T, p_full=p_full, q_v=q_v, dp=dp, config=cloud_cfg, q_cloud=q_c,
            q_ice=jnp.zeros_like(q_c),
            cloud_fraction_override=jnp.full((1, 4), 0.5),
            # cam6_clubb's tropopause switch needs these; harmless to the others.
            lat=jnp.zeros((1,)), p_half=p_half,
            # cam6_clubb's aist top cut reads the run's resolved CLUBB config.
            clubb_config=resolved_clubb_config(turbulence_config_for(cfg)), **kw)
    raw = q_c * dp / constants.g
    if thinned:
        assert cloud_cfg.cloud_optics_inhomogeneity == "two_region"
        with pytest.raises(ValueError, match="two_region"):
            props()
        p = props(subcolumn_inhomogeneity=True)
    else:
        p = props()
    ratio = float(jnp.sum(p.lwp) / jnp.sum(raw))
    assert ratio == 1.0, f"expected the raw path, got ratio {ratio}"


def test_sundqvist_l36_deck_still_round_trips():
    """The outgoing production deck stays RUNNABLE and unchanged under its new
    name, so every result measured against it reproduces -- including
    cam6_base60, the paired baseline of the CAM6 run-1 comparison.  It must
    carry NEITHER numerical lever, which is what makes it that baseline."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    cfg_file = _repo_root() / "config" / "amip" / "amip_sundqvist_l36.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(cfg_file), parser))
    args = _postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser)
    assert args.resolution == 6
    assert args.nlev == 36
    assert args.vertical_coord == "sigma"
    assert args.discretization == "mpas"
    assert args.dt == 112.5
    assert args.mpas_vert_advection_scheme == "van_leer"
    cfg = build_config_from_args(args)
    # The deck is silent on the damper, so the CLI dest stays None and the
    # CODE default is what the run gets.  Assert the RESOLVED value, which is
    # what makes this deck the neither-lever baseline.
    assert cfg.dycore.mpas_div_damp4_scale == 0.0
    assert cfg.convection == "bechtold"
    # User decision 2026-10-30: production runs the SMOOTH Bechtold chain
    # (the faithful IFS path is oracle-only, issue #2281), with the CMT-off
    # and 0.8 rain-split pins it last ran with (resolved, not just the keys).
    from legoesm.driver.physics_pipeline import convection_config_for
    _bech = convection_config_for(cfg).bechtold
    assert _bech.use_ifs_ascent is False
    assert _bech.enable_cmt is False
    assert _bech.precip_efficiency == pytest.approx(0.8)
    assert cfg.cloud_scheme == "sundqvist"
    assert cfg.gravity_wave_drag == "mcfarlane+e3sm_cam"
    assert cfg.surface_bulk_scheme == "coare3"
    assert cfg.cloud_rh_crit == pytest.approx(0.85)
    assert cfg.cloud_q_c_diagnostic == pytest.approx(5e-6)
    # This deck RUNS PROGNOSTIC CLUBB, so the 2026-09-24 three-row decision
    # could reach it -- it must not.  The campaign pair's pre-registration
    # rests on this deck resolving to the OPPOSITE of all three rows, through
    # the driver, on every config the lever reaches.
    assert cfg.turbulence == "clubb" and cfg.clubb_prognostic is True
    assert cfg.clubb_liquid_partition is False
    assert cfg.hard_saturation_adjustment is True
    assert cfg.hard_sat_ice_curve is True
    from legoesm.driver.physics_pipeline import (
        _resolve_microphysics, turbulence_config_for,
    )
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )
    assert materialize_sub_config(
        turbulence_config_for(cfg)).liquid_partition is False
    assert _resolve_microphysics(cfg)[1].liquid_from_closure is False
    # Old configuration KEEPS the in-cloud inhomogeneity thinning (user
    # decision 2026-09-25): two_region at fsd 1.0, now the subcolumn lane's.
    assert cfg.cloud_optics_inhomogeneity == "two_region"
    assert cfg.cloud_fsd == 1.0
    _assert_optics_thinning(cfg, thinned=True)


# The RESOLVED Bechtold leaf of amip_sundqvist_l36.yaml as built at the
# commit before #2249 (fec6aacafe^1), i.e. the smooth chain production last
# ran.  Captured by building that commit; a drift in any leaf value -- a moved
# code default included -- fails here instead of silently changing the runs.
_SMOOTH_BECHTOLD_LEAF_PRE2249 = {
    'M_b_max': 0.05, 'autoconv_pe_max': 0.9, 'autoconv_q_c_crit': 0.0005,
    'buoyancy_death_memory': False, 'capdcycl_land_tau_scale': 1.0,
    'cape_pbl_depth': 500.0, 'cape_qadv_weight': 0.8, 'cape_sharpness': 0.1,
    'cape_threshold': 70.0, 'cloud_depth_deep': 3000.0,
    'cloud_depth_shallow_max': 1500.0, 'cmt_c_d': 0.7, 'cmt_c_u': 0.7,
    'delta_deep': 7.5e-05, 'delta_midlevel': 0.0002, 'delta_shallow': 7.5e-05,
    'depth_split_sharpness': 0.001, 'dnoprc': 0.0003, 'downdraft_RH_min': 0.2,
    'downdraft_alpha': 0.3, 'downdraft_detrain_scale_m': 700.0,
    'downdraft_entrain_rate': 0.0003, 'downdraft_evap_efficiency': 0.05,
    'downdraft_rh_sharpness': 10.0, 'downdraft_transport': False, 'dx_m': 0.0,
    'enable_cmt': False, 'enable_downdraft': True, 'enable_stochastic': False,
    'epsilon_deep': 0.00175, 'epsilon_midlevel': 0.0001,
    'epsilon_shallow': 0.0035, 'ifs_hard_switches': False,
    'ifs_openifs_cloud_top_fixer': False, 'ifs_enthalpy_correction': 'exact',
    'ifs_shallow_nosupply': 'zero', 'ifs_variant': 'openifs',
    'ifs_shallow_supply_width_w_m2': 1.0, 'lcl_membership_sharpness': 2.0,
    'mc_normalize_scale': 0.05, 'p_conv_top_pa': 15000.0, 'parcel_dT': 0.5,
    'parcel_dq': 0.001, 'precip_efficiency': 0.8,
    'precip_split_scheme': 'constant', 'rain_vapor_sink': 'formation',
    'rhebc_land': 0.75, 'rhebc_land_deep': 0.7, 'rprcon': 0.0014,
    'snow_refill_width_kg_m2_s': 1e-08,
    'stochastic_amplitude': 0.5, 'stochastic_decorrelation': 7200.0,
    'subcloud_evap_scale': 1.0, 'subsidence_solve': 'implicit_flux',
    'tau_M_u_relax': 1800.0, 'tau_bl': 3600.0, 'theta_implicit': 1.0,
    'use_convective_turnover_tau': True, 'use_ifs_ascent': False,
    'use_ifs_capdcycl': True, 'use_ifs_cape_closure': True,
    'use_ifs_cape_qadv': False, 'use_ifs_downdraft': True,
    'use_ifs_inplume_precip': True, 'use_ifs_land_rhebc': True,
    'use_ifs_shallow_closure': False, 'use_ifs_snow_melt': True,
    'use_ifs_subcloud_evap': True, 'use_pbl_cape': True,
}


def _sundqvist_l36_bechtold_decks():
    """Every config/amip deck whose include chain reaches amip_sundqvist_l36,
    with ``include:`` read and resolved as the loader does (YAML value: a path or
    a list of paths, relative to the including file)."""
    import yaml
    amip = (_repo_root() / "config" / "amip").resolve()
    base = amip / "amip_sundqvist_l36.yaml"

    def reaches_base(deck, seen):
        doc = yaml.safe_load(deck.read_text(encoding="utf-8")) or {}
        refs = (doc.get("include") if isinstance(doc, dict) else None) or []
        paths = [(deck.parent / ref).resolve()
                 for ref in (refs if isinstance(refs, list) else [refs])]
        return base in paths or any(
            reaches_base(p, seen | {p}) for p in paths if p not in seen)

    return [f.name for f in sorted(amip.glob("*.yaml"))
            if reaches_base(f.resolve(), {f.resolve()})]


def _bechtold_leaf(deck):
    from legoesm.driver.run_config_yaml import load_yaml_config
    from legoesm.driver.physics_pipeline import convection_config_for
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(
        str(_repo_root() / "config" / "amip" / deck), parser))
    cfg = build_config_from_args(
        _postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    return cfg, convection_config_for(cfg).bechtold


def test_sundqvist_l36_and_inheritors_resolve_to_the_smooth_bechtold_chain():
    """User decision 2026-10-30: production runs the smooth Bechtold chain
    (IFS CUMASTRN path off, issue #2281).  The base deck and every Bechtold
    deck inheriting it resolve to the pre-#2249 leaf, field for field."""
    decks = _sundqvist_l36_bechtold_decks()
    # The walk must find at least the inheritors known today (non-vacuous).
    assert {"amip_production_l36.yaml", "amip_campaign_mpas.yaml",
            "amip_aug13_control.yaml", "amip_aug13_land.yaml",
            "amip_reference_r5_land.yaml",
            "amip_sundqvist_latlon24.yaml"} <= set(decks), decks
    known = {"amip_sundqvist_l36.yaml", "amip_production_l36.yaml",
             "amip_campaign_mpas.yaml", "amip_aug13_control.yaml",
             "amip_aug13_land.yaml", "amip_reference_r5_land.yaml"}
    for deck in ["amip_sundqvist_l36.yaml"] + decks:
        cfg, leaf = _bechtold_leaf(deck)
        if cfg.convection != "bechtold":
            # Only a deck that is not one of the known Bechtold decks may
            # select another scheme (amip_sundqvist_latlon24: sbm).
            assert deck not in known, (deck, cfg.convection)
            continue
        assert leaf._asdict() == dict(_SMOOTH_BECHTOLD_LEAF_PRE2249, icon_lpi=False, icon_lfd=False), deck


def test_config_yaml_explicit_cli_flag_overrides_file():
    """Precedence: an explicit CLI flag wins over the --config file default."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    cfg_file = _repo_root() / "config" / "amip" / "amip_production.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(cfg_file), parser))
    args = _postprocess_args(
        parser.parse_args(_AMIP_DUMMY_PATHS + ["--convection", "bechtold"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.convection == "bechtold"


def test_params_flag_parses():
    parser = build_arg_parser()
    args = parser.parse_args(_AMIP_DUMMY_PATHS + ["--params", "x.yaml"])
    assert args.params == "x.yaml"


def test_params_calibration_applies_to_atm_experimentconfig(tmp_path):
    """A --params calibration entry (registry qualified name) applies to the
    flattened ExperimentConfig scalar via the atm scalar-param map — the same
    path run_amip.main() takes (issue #691)."""
    from legoesm.driver.run_config_yaml import (
        apply_params_to_config,
        build_atm_scalar_param_map,
        load_params_config,
    )
    parser = build_arg_parser()
    cfg = build_config_from_args(
        _postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    p = tmp_path / "params.yaml"
    p.write_text("atm.clouds.CloudConfig.q_c_diagnostic: 3.0e-4\n")
    out = apply_params_to_config(
        cfg, load_params_config(str(p)), driver="run_amip",
        scalar_param_map=build_atm_scalar_param_map())
    assert out.cloud_q_c_diagnostic == 3.0e-4


def test_aimip_louis_preserves_resolved_surface_scheme():
    """The AIMIP Louis injection must KEEP the run-resolved surface bulk_scheme +
    gustiness (coare3/300) rather than reverting to to_louis_config's default
    constant surface — the clobber that silently made --surface-bulk-scheme a
    no-op on every AIMIP run (anemic evaporation, hfls ~6 vs ~88)."""
    from legoesm.atmosphere.physics.turbulence.config import LouisConfig, SurfaceLayerConfig

    from scripts.run.run_amip import _louis_with_preserved_surface
    # trained Louis carries a DEFAULT (constant) surface, exactly as
    # to_louis_config() builds it from the trained Cd/Ch/z0:
    trained = LouisConfig(surface=SurfaceLayerConfig(Cd_neutral=1.5e-3))
    assert trained.surface.bulk_scheme == "constant"
    # _resolve_turbulence had already applied coare3 + gustiness 300:
    resolved = LouisConfig(surface=SurfaceLayerConfig(
        bulk_scheme="coare3", gustiness_w_zi=300.0,
        z_ref_model_level=False, ocean_q_sfc_saline=True))
    out = _louis_with_preserved_surface(trained, resolved)
    assert out.surface.bulk_scheme == "coare3"        # preserved, not clobbered
    assert out.surface.gustiness_w_zi == 300.0
    assert out.surface.Cd_neutral == 1.5e-3           # trained Cd/Ch/z0 kept
    # the run-resolved surface switches survive too (they were dropped, so
    # --no-surface-z-ref-model-level never reached the trained lane); the
    # values are chosen AGAINST the scheme defaults so a drop is visible
    assert out.surface.z_ref_model_level is False
    assert out.surface.ocean_q_sfc_saline is True
    # the production shape (codex round 2): the trained Louis config pins the
    # height switch False (AIMIP substitutes air T for a missing surface) and
    # the run-resolved surface carries the scheme default True -- the AMIP
    # lane has a real surface temperature, so the resolved value must win
    from legoesm.training.aimip_params import AIMIPClassicalParams
    trained_real = AIMIPClassicalParams.from_defaults().to_louis_config()
    assert trained_real.surface.z_ref_model_level is False
    resolved_default = LouisConfig(surface=SurfaceLayerConfig(bulk_scheme="coare3"))
    assert _louis_with_preserved_surface(trained_real, resolved_default).surface.z_ref_model_level is True
    # the RULE 5 widths survive too (a requested 0 = hard limit was reset)
    resolved_w = LouisConfig(surface=SurfaceLayerConfig(
        bulk_scheme="coare3", unstable_scheme="gfs",
        most_zeta_cap_width=0.0, gfs_unstable_join_width=0.0))
    out_w = _louis_with_preserved_surface(trained, resolved_w).surface
    assert out_w.most_zeta_cap_width == 0.0
    assert out_w.gfs_unstable_join_width == 0.0


def test_aimip_louis_preserve_surface_noop_without_prev():
    """No prior turbulence config (e.g. turbulence was none) -> trained Louis
    returned unchanged."""
    from legoesm.atmosphere.physics.turbulence.config import LouisConfig, SurfaceLayerConfig

    from scripts.run.run_amip import _louis_with_preserved_surface
    trained = LouisConfig(surface=SurfaceLayerConfig())
    assert _louis_with_preserved_surface(trained, None) is trained


def test_sundqvist_tuning_flags_round_trip_and_override():
    """--sundqvist-{qc-crit,rh-crit,auto-rate} parse and override a
    SundqvistConfig with final precedence; unset knobs stay at the base."""
    from legoesm.atmosphere.physics.microphysics.config import SundqvistConfig

    from scripts.run.run_amip import _apply_sundqvist_overrides
    parser = build_arg_parser()
    d = parser.parse_args(["--dataset", "analytical"])
    assert (d.sundqvist_qc_crit, d.sundqvist_rh_crit, d.sundqvist_auto_rate) == (
        None, None, None)
    args = parser.parse_args(["--dataset", "analytical",
                              "--sundqvist-qc-crit", "1e-4",
                              "--sundqvist-rh-crit", "0.6"])
    base = SundqvistConfig()                       # qc_crit 5e-4, rh_crit 0.8
    out = _apply_sundqvist_overrides(base, args)
    assert out.qc_crit == 1e-4 and out.rh_crit == 0.6
    assert out.auto_rate == base.auto_rate         # untouched knob unchanged


def test_sundqvist_overrides_noop_without_flags():
    """No override flags -> the SAME config object (identity)."""
    from legoesm.atmosphere.physics.microphysics.config import SundqvistConfig

    from scripts.run.run_amip import _apply_sundqvist_overrides
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    base = SundqvistConfig()
    assert _apply_sundqvist_overrides(base, args) is base


def test_sundqvist_overrides_noop_for_non_sundqvist_micro():
    """A sundqvist override is ignored when microphysics != sundqvist."""
    from legoesm.atmosphere.physics.microphysics.config import SundqvistConfig

    from scripts.run.run_amip import _apply_sundqvist_overrides
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical",
                              "--microphysics", "morrison",
                              "--sundqvist-qc-crit", "1e-4"])
    base = SundqvistConfig()
    assert _apply_sundqvist_overrides(base, args) is base


def test_sundqvist_flags_reject_out_of_bounds():
    """Out-of-range tunables fail LOUDLY (argparse accepts any float)."""
    from scripts.run.run_amip import _validate_sundqvist_flags
    parser = build_arg_parser()
    # (positive values only — argparse parses a leading '-' as a flag)
    for flag, bad in [("--sundqvist-qc-crit", "1.0"),      # >> 1.5e-3
                      ("--sundqvist-rh-crit", "0.2"),       # < 0.5
                      ("--sundqvist-auto-rate", "1e-5")]:   # < 1e-4 floor
        args = parser.parse_args(["--dataset", "analytical", flag, bad])
        with pytest.raises(SystemExit):
            _validate_sundqvist_flags(args, parser)


def test_sundqvist_flags_in_bounds_ok():
    from scripts.run.run_amip import _validate_sundqvist_flags
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical",
                              "--sundqvist-qc-crit", "1e-4",
                              "--sundqvist-rh-crit", "0.6",
                              "--sundqvist-auto-rate", "5e-3"])
    _validate_sundqvist_flags(args, parser)   # no raise


def test_sundqvist_flags_rejected_on_mpas_spectral():
    """The overrides are refused on backends that rebuild MicrophysicsConfig at
    run() (MPAS/spectral) and would silently ignore them."""
    from scripts.run.run_amip import _validate_sundqvist_flags
    parser = build_arg_parser()
    mpas = parser.parse_args(["--dataset", "analytical", "--grid-type", "voronoi",
                              "--sundqvist-qc-crit", "1e-4"])
    with pytest.raises(SystemExit):
        _validate_sundqvist_flags(mpas, parser)
    # but no override flags -> no raise even on MPAS
    bare = parser.parse_args(["--dataset", "analytical", "--grid-type", "voronoi"])
    _validate_sundqvist_flags(bare, parser)


def test_evaluate_flags_flow_to_config():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--cmip-output",
        "--evaluate",
        "--evaluation-suite", "Tier1_sanity_checks", "Tier2_atmosphere_monthly",
        "--evaluation-model-id", "legoESM-1-0-test",
        "--evaluation-experiment-id", "amip",
        "--evaluation-variant-id", "r1i1p1f1",
        "--evaluation-data-root-dir", "/tmp/climateeval_data",
        "--evaluation-timerange", "19790101/19791231",
        "--evaluation-fail-missing",
        "--evaluation-download",
        "--evaluation-climateeval-python", "/tmp/climateeval_env/bin/python",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)

    ev = cfg.output.evaluation
    assert ev.enabled is True
    assert ev.suites == ("Tier1_sanity_checks", "Tier2_atmosphere_monthly")
    assert ev.model_id == "legoESM-1-0-test"
    assert ev.data_root_dir == "/tmp/climateeval_data"
    assert ev.timerange == "19790101/19791231"
    assert ev.fail_on_missing_data is True
    assert ev.download_missing_data is True
    assert ev.climateeval_python == "/tmp/climateeval_env/bin/python"


def test_evaluate_defaults_off():
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.output.evaluation.enabled is False


def test_evaluate_default_suites_empty_means_all_tiers():
    """With --evaluate but no --evaluation-suite, suites is empty — the runner
    then discovers + runs ALL bundled suites (every tier)."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--cmip-output", "--evaluate",
        "--evaluation-climateeval-python", sys.executable,
        "--evaluation-data-root-dir", "/tmp",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.output.evaluation.suites == ()


def test_evaluate_requires_cmip_output_rejected():
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--evaluate"])
    with pytest.raises(SystemExit):
        _postprocess_args(args, parser)


def test_evaluate_climateeval_python_unset_rejected():
    """--evaluate with no climateeval_python configured fails LOUDLY at
    validate_strict, before the (multi-hour) run ever starts."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--cmip-output", "--evaluate",
        "--evaluation-data-root-dir", "/tmp",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.output.evaluation.climateeval_python == ""
    with pytest.raises(ValueError, match="climateeval_python"):
        cfg.validate_strict()


def test_evaluate_climateeval_python_nonexistent_rejected():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--cmip-output", "--evaluate",
        "--evaluation-climateeval-python", "/no/such/interpreter",
        "--evaluation-data-root-dir", "/tmp",
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="climateeval_python"):
        cfg.validate_strict()


def test_evaluate_data_root_dir_unset_rejected(tmp_path):
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--cmip-output", "--evaluate",
        "--evaluation-climateeval-python", sys.executable,
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="data_root_dir"):
        cfg.validate_strict()


def test_evaluate_valid_climateeval_config_passes(tmp_path):
    """A real, executable interpreter + a real directory clears validate_strict."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical", "--cmip-output", "--evaluate",
        "--evaluation-climateeval-python", sys.executable,
        "--evaluation-data-root-dir", str(tmp_path),
    ])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.validate_strict() is None


def test_evaluate_climateeval_python_env_var_default(monkeypatch):
    monkeypatch.setenv("LEGOESM_CLIMATEEVAL_PYTHON", "/env/climateeval/bin/python")
    monkeypatch.setenv("LEGOESM_CLIMATEEVAL_DATA_ROOT", "/env/climateeval_data")
    parser = build_arg_parser()
    args = parser.parse_args(["--dataset", "analytical", "--cmip-output", "--evaluate"])
    args = _postprocess_args(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.output.evaluation.climateeval_python == "/env/climateeval/bin/python"
    assert cfg.output.evaluation.data_root_dir == "/env/climateeval_data"


def test_cloud_sensitivity_flags_round_trip_and_validate():
    """--cloud-p-xr / --cloud-alpha-xr thread into ExperimentConfig; out-of-range
    values fail validate_strict (the xu_randall cloud-fraction sensitivity knobs
    for flattening the moisture-driven overcast runaway)."""
    parser = build_arg_parser()
    d = parser.parse_args(["--dataset", "analytical"])
    assert d.cloud_p_xr is None and d.cloud_alpha_xr is None
    args = _postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--cloud-p-xr", "0.7",
         "--cloud-alpha-xr", "20"]), parser)
    cfg = build_config_from_args(args)
    assert cfg.cloud_p_xr == 0.7 and cfg.cloud_alpha_xr == 20.0
    # unset -> None (byte-identical: CloudConfig default preserved)
    base = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert base.cloud_p_xr is None and base.cloud_alpha_xr is None
    # both bounds enforced by validate_strict
    for flag, val in [("--cloud-p-xr", "5.0"), ("--cloud-alpha-xr", "5000")]:
        bad = build_config_from_args(_postprocess_args(parser.parse_args(
            ["--dataset", "analytical", flag, val]), parser))
        with pytest.raises(Exception):
            bad.validate_strict()


def test_cloud_sensitivity_flags_allowed_on_mpas_spectral():
    """#870 Phase 1 FLIPS the old rejection: --cloud-p-xr/--cloud-alpha-xr now
    REACH the standalone MPAS/spectral radiation (via
    model_driver._standalone_cloud_config reading the same experiment fields),
    so the guard must accept them on every backend — the pre-#870 hard
    rejection blocked a working feature with a false message."""
    from scripts.run.run_amip import _validate_cloud_sensitivity_flags
    parser = build_arg_parser()
    # MPAS + the flags: NO raise (they thread via _standalone_cloud_config).
    mpas = parser.parse_args(["--dataset", "analytical", "--grid-type", "voronoi",
                              "--cloud-p-xr", "0.7"])
    _validate_cloud_sensitivity_flags(mpas, parser)
    # And the values flow into ExperimentConfig on the MPAS path too.
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--grid-type", "voronoi",
         "--cloud-p-xr", "0.7", "--cloud-alpha-xr", "20.0"]), parser))
    assert cfg.cloud_p_xr == 0.7 and cfg.cloud_alpha_xr == 20.0
    # FV path unchanged: no raise with or without flags.
    _validate_cloud_sensitivity_flags(
        parser.parse_args(["--dataset", "analytical", "--cloud-p-xr", "0.7"]),
        parser)


def test_distributed_mode_flag_flows_to_config():
    """--distributed-mode {mpi,spmd} round-trips into ExperimentConfig
    (production cs_spmd is config-file-only without this flag)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.distributed_mode == "mpi"

    cfg_spmd = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--distributed", "--distributed-mode", "spmd",
    ]), parser))
    assert cfg_spmd.distributed is True
    assert cfg_spmd.distributed_mode == "spmd"
    # spmd is a validate_strict-legal combination on the default cube grid;
    # checkpoints + diagnostics are ALSO legal now (cs_spmd steps 5a-5c).
    cfg_spmd._replace(output=cfg_spmd.output._replace(
        diag_days=0, checkpoint_days=0)).validate_strict()

    # Unknown mode is an argparse-level refusal (choices).
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical",
                           "--distributed-mode", "bogus"])


def test_moisture_flux_form_flag_flows_to_dycore_config():
    """#771: --moisture-flux-form must reach the DycoreConfig (which the
    component factory threads into CDGridPrimitiveEquationConfig). Default off;
    --no-moisture-flux-form explicit off."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.moisture_flux_form is False   # default off

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--moisture-flux-form",
    ]), parser))
    assert cfg_on.dycore.moisture_flux_form is True

    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-moisture-flux-form",
    ]), parser))
    assert cfg_off.dycore.moisture_flux_form is False


def test_mpas_nu_vert4_t_flag_flows_to_dycore_config():
    """#930: --mpas-nu-vert4-t must reach the DycoreConfig (which the component
    factory threads into MPASPrimitiveEquationConfig.nu_vert4_T — the vertical
    2Δσ-checkerboard cure).  Production default is ON (nonzero); 0 disables."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.mpas_nu_vert4_T > 0.0   # cure on by default

    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-nu-vert4-t", "0",
    ]), parser))
    assert cfg_off.dycore.mpas_nu_vert4_T == 0.0

    cfg_set = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-nu-vert4-t", "5e-6",
    ]), parser))
    assert cfg_set.dycore.mpas_nu_vert4_T == pytest.approx(5e-6)


def test_mpas_nu_vert4_tracer_flag_flows_to_dycore_config():
    """--mpas-nu-vert4-tracer reaches DycoreConfig.mpas_nu_vert4_tracer (the
    factory threads it into MPASPrimitiveEquationConfig.nu_vert4_tracer).
    Absent = None (tracers follow the T rate); 0 leaves the T rate alone."""
    from legoesm.driver.config import DycoreConfig
    assert DycoreConfig().mpas_nu_vert4_tracer is None
    parser = build_arg_parser()
    assert parser.parse_args([]).mpas_nu_vert4_tracer is None
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.mpas_nu_vert4_tracer is None
    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-nu-vert4-t", "2e-6",
        "--mpas-nu-vert4-tracer", "0",
    ]), parser))
    assert cfg_off.dycore.mpas_nu_vert4_tracer == 0.0
    assert cfg_off.dycore.mpas_nu_vert4_T == pytest.approx(2e-6)
    cfg_off.validate_strict()
    cfg_set = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-nu-vert4-tracer", "5e-6",
    ]), parser))
    assert cfg_set.dycore.mpas_nu_vert4_tracer == pytest.approx(5e-6)
    assert cfg_set.dycore.mpas_nu_vert4_T == cfg_default.dycore.mpas_nu_vert4_T


def test_multicontroller_coordinator_flags_parse():
    """Route-B flags round-trip through the parser (they are RUN args consumed
    in main() for the jax.distributed bootstrap, not ExperimentConfig fields)."""
    parser = build_arg_parser()
    a = parser.parse_args(["--enable-latlon-spmd", "--multicontroller",
                           "--coordinator", "localhost:12455"])
    assert a.multicontroller is True
    assert a.coordinator == "localhost:12455"
    # Default: single-controller (both off).
    d = parser.parse_args(["--dataset", "analytical"])
    assert d.multicontroller is False
    assert d.coordinator is None


def test_multicontroller_requires_enable_latlon_spmd(capsys):
    """--multicontroller without --enable-latlon-spmd is refused in main()
    BEFORE any device work (it is only the route-B transport for that lane)."""
    from scripts.run.run_amip import main
    with pytest.raises(SystemExit):
        main(["--ic", "default", "--grid-type", "latlon",
              "--dataset", "analytical", "--multicontroller"])
    assert "requires --enable-latlon-spmd" in capsys.readouterr().err


def test_top_sponge_flags_flow_to_dycore_config():
    """#836: --sponge-coeff/--sponge-width-m/--sponge-shape/--sponge-scale-height-m
    round-trip into DycoreConfig; default sponge_coeff=0 keeps the sponge OFF."""
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.dycore.sponge_coeff == 0.0          # default OFF

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--sponge-coeff", "1.157e-5",
        "--sponge-width-m", "12000.0",
        "--sponge-shape", "sam_rational",
        "--sponge-scale-height-m", "8000.0",
    ]), parser))
    assert cfg_on.dycore.sponge_coeff == 1.157e-5
    assert cfg_on.dycore.sponge_width_m == 12000.0
    assert cfg_on.dycore.sponge_shape == "sam_rational"
    assert cfg_on.dycore.sponge_scale_height_m == 8000.0


def test_sb81_omega_conversion_flag_flows_to_dycore_config():
    """#1029 ω-side: --sb81-omega-conversion round-trips into DycoreConfig;
    default ON (energy-consistent SB81 conversion); --no-... selects the
    legacy arithmetic form."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.sb81_omega_conversion is True   # default ON

    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-sb81-omega-conversion",
    ]), parser))
    assert cfg_off.dycore.sb81_omega_conversion is False


def test_vertical_form_flag_flows_to_dycore_config():
    """--vertical-form round-trips into DycoreConfig (default "legacy"); an
    unknown form, or a non-legacy form off the lat-lon / MPAS hydrostatic
    lanes, fails validate_strict."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.vertical_form == "auto"
    cfg_as83 = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--grid-type", "mpas", "--discretization",
        "mpas", "--vertical-form", "as83",
    ]), parser))
    assert cfg_as83.dycore.vertical_form == "as83"
    cfg_as83.validate_strict()
    with pytest.raises(ValueError, match="vertical_form must be 'auto' or one of"):
        cfg_as83._replace(dycore=cfg_as83.dycore._replace(
            vertical_form="bogus")).validate_strict()
    cube = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--grid-type", "cubed_sphere",
        "--discretization", "fv3_duo", "--vertical-form", "as83",
    ]), parser))
    with pytest.raises(ValueError, match="vertical_form='as83' is only wired"):
        cube.validate_strict()
    sig = cfg_as83._replace(grid=cfg_as83.grid._replace(vertical_coord="sigma"))
    with pytest.raises(ValueError, match="needs a hybrid"):
        sig.validate_strict()
    band = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--grid-type", "latlon", "--discretization",
        "latlon_cgrid", "--vertical-form", "as83",
    ]), parser))
    band.validate_strict()
    # as83 is band-aware (serial-parity tests: lat-band SPMD, MPI, 2-D tiles)
    band._replace(enable_latlon_spmd=True).validate_strict()
    with pytest.raises(ValueError, match="untested on the lat-lon MPI"):
        band._replace(dycore=band.dycore._replace(vertical_form="sb81_theta"),
                      enable_tiled_dycore=True).validate_strict()


@pytest.mark.parametrize("grid_type,discretization,grid_args", [
    ("latlon", "latlon_cgrid", ("latlon", 16)),
    ("mpas", "mpas", ("mpas", 2)),
])
def test_factory_threads_vertical_form_into_the_dycore(grid_type, discretization,
                                                       grid_args):
    """--vertical-form reaches the built lat-lon / MPAS dycore's config."""
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import standard_hybrid_levels
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--grid-type", grid_type, "--discretization",
        discretization, "--vertical-form", "sb81_theta",
    ]), parser))
    model = create_atmosphere_dycore(cfg, create_grid(*grid_args), standard_hybrid_levels(8))
    assert model.config.vertical_form == "sb81_theta"


@pytest.mark.parametrize("deck,expected_form", [
    ("amip_production.yaml", "as83"),
    ("amip_production_latlon48.yaml", "as83"),
    ("amip_production_spectral_t31.yaml", "legacy"),
    ("amip_production_fv3duo_c24.yaml", "legacy"),
])
def test_production_decks_select_vertical_form(deck, expected_form):
    """Production selects as83 on MPAS and lat-lon; legacy on spectral and FV3 duo."""
    from pathlib import Path

    from legoesm.driver.run_config_yaml import load_yaml_config
    keys = load_yaml_config(
        Path(__file__).resolve().parents[2] / "config" / "amip" / deck, build_arg_parser())
    assert keys["vertical_form"] == expected_form


def test_budget_ledger_flag_flows_to_output_config():
    """--budget-ledger (per-process budget attribution diagnostic)
    round-trips into OutputConfig; default OFF = byte-identical model."""
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.output.budget_ledger is False   # default OFF

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--budget-ledger",
    ]), parser))
    assert cfg_on.output.budget_ledger is True

    # BooleanOptionalAction: a YAML-true value stays CLI-overridable.
    cfg_neg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-budget-ledger",
    ]), parser))
    assert cfg_neg.output.budget_ledger is False


def test_momentum_budget_diag_flag_flows_to_output_config():
    """--momentum-budget-diag round-trips into OutputConfig; default OFF."""
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.output.momentum_budget_diag is False
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--momentum-budget-diag",
    ]), parser))
    assert cfg_on.output.momentum_budget_diag is True


def test_convective_precip_efficiency_allows_bechtold():
    """--convective-precip-efficiency now round-trips for bechtold (shared
    split_convective_rain), not just tiedtke; a non-supporting scheme still
    errors."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--convection", "bechtold",
        "--convective-precip-efficiency", "0.6",
    ]), parser))
    assert cfg.convection == "bechtold"
    assert cfg.convective_precip_efficiency == 0.6

    # a scheme without the rain split is rejected at parse time
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical",
            "--convection", "kuo",
            "--convective-precip-efficiency", "0.6",
        ]), parser)


def test_bechtold_conv_top_pa_flows_to_config():
    """--bechtold-conv-top-pa round-trips into ExperimentConfig (the Bechtold
    plume-termination stability cap); default 15000 Pa (150 hPa)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.bechtold_conv_top_pa == 15000.0

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--bechtold-conv-top-pa", "12000",
    ]), parser))
    assert cfg.bechtold_conv_top_pa == 12000.0


def test_new_convection_knobs_validate_bounds():
    """validate_strict rejects out-of-range convective_precip_efficiency and
    a non-positive bechtold_conv_top_pa (codex audit MEDIUM)."""
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="convective_precip_efficiency"):
        ExperimentConfig(convective_precip_efficiency=1.5).validate_strict()
    with pytest.raises(ValueError, match="bechtold_conv_top_pa"):
        ExperimentConfig(bechtold_conv_top_pa=0.0).validate_strict()
    # in-range passes
    ExperimentConfig(convective_precip_efficiency=0.6,
                     bechtold_conv_top_pa=15000.0).validate_strict()


def test_convective_precip_split_round_trips():
    """--convective-precip-split + autoconv params round-trip into
    ExperimentConfig (the physical Sundqvist autoconversion selector)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.convective_precip_split == "constant"
    assert cfg_default.autoconv_q_c_crit == 5.0e-4
    assert cfg_default.autoconv_pe_max == 0.9

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--convection", "bechtold",
        "--convective-precip-split", "autoconversion",
        "--autoconv-q-c-crit", "8e-4",
        "--autoconv-pe-max", "0.8",
    ]), parser))
    assert cfg.convective_precip_split == "autoconversion"
    assert cfg.autoconv_q_c_crit == 8e-4
    assert cfg.autoconv_pe_max == 0.8

    # an unknown selector is rejected at parse time (argparse choices)
    with pytest.raises(SystemExit):
        parser.parse_args([
            "--dataset", "analytical",
            "--convective-precip-split", "garbage",
        ])


def test_convective_precip_split_validate_bounds():
    """validate_strict rejects an unknown split scheme + out-of-range autoconv
    params; the in-range physical config passes."""
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="convective_precip_split"):
        ExperimentConfig(convective_precip_split="garbage").validate_strict()
    with pytest.raises(ValueError, match="autoconv_q_c_crit"):
        ExperimentConfig(autoconv_q_c_crit=0.0).validate_strict()
    with pytest.raises(ValueError, match="autoconv_pe_max"):
        ExperimentConfig(autoconv_pe_max=1.5).validate_strict()
    ExperimentConfig(convective_precip_split="autoconversion",
                     autoconv_q_c_crit=5.0e-4, autoconv_pe_max=0.9).validate_strict()


def test_bechtold_downdraft_round_trips_and_threads():
    """--bechtold-downdraft-evap/-alpha/-rh-min round-trip into ExperimentConfig
    and thread into the hot-loop BechtoldConfig (the marine humid-BL evaporation
    lever, #847)."""
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-downdraft-evap", "0.3",
        "--bechtold-downdraft-alpha", "0.5",
        "--bechtold-downdraft-rh-min", "0.6",
    ]), parser))
    assert (cfg.bechtold_downdraft_evap, cfg.bechtold_downdraft_alpha,
            cfg.bechtold_downdraft_rh_min) == (0.3, 0.5, 0.6)
    _fn, cc = _resolve_convection(cfg)
    assert (cc.downdraft_evap_efficiency, cc.downdraft_alpha,
            cc.downdraft_RH_min) == (0.3, 0.5, 0.6)
    # default keeps the weak BechtoldConfig defaults (byte-identical)
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    dcc = _resolve_convection(d)[1]
    assert (dcc.downdraft_evap_efficiency, dcc.downdraft_alpha,
            dcc.downdraft_RH_min) == (0.05, 0.3, 0.2)


def test_bechtold_downdraft_validate_bounds():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="bechtold_downdraft_evap"):
        ExperimentConfig(bechtold_downdraft_evap=0.9).validate_strict()   # > 0.5
    with pytest.raises(ValueError, match="bechtold_downdraft_alpha"):
        ExperimentConfig(bechtold_downdraft_alpha=1.5).validate_strict()  # > 0.9
    with pytest.raises(ValueError, match="bechtold_downdraft_rh_min"):
        ExperimentConfig(bechtold_downdraft_rh_min=1.5).validate_strict()  # > 1.0
    ExperimentConfig(bechtold_downdraft_evap=0.3, bechtold_downdraft_alpha=0.5,
                     bechtold_downdraft_rh_min=0.6).validate_strict()


def test_bechtold_downdraft_transport_round_trips_and_threads():
    """--bechtold-downdraft-transport/-entrain-rate/-detrain-scale round-trip
    into ExperimentConfig and thread into the hot-loop BechtoldConfig (the
    marine-BL ventilation lever); default OFF is byte-identical."""
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-downdraft-transport",
        "--bechtold-downdraft-entrain-rate", "3e-4",
        "--bechtold-downdraft-detrain-scale", "500",
    ]), parser))
    assert cfg.bechtold_downdraft_transport is True
    assert cfg.bechtold_downdraft_entrain_rate == 3e-4
    assert cfg.bechtold_downdraft_detrain_scale_m == 500.0
    cc = _resolve_convection(cfg)[1]
    assert cc.downdraft_transport is True
    assert cc.downdraft_entrain_rate == 3e-4
    assert cc.downdraft_detrain_scale_m == 500.0
    # default OFF => byte-identical BechtoldConfig downdraft defaults
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    dcc = _resolve_convection(d)[1]
    assert dcc.downdraft_transport is False
    assert (dcc.downdraft_entrain_rate,
            dcc.downdraft_detrain_scale_m) == (3.0e-4, 700.0)  # IFS ENTRDD
    # --no- turns OFF a config-file default
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--no-bechtold-downdraft-transport"]), parser))
    assert off.bechtold_downdraft_transport is False


def test_bechtold_downdraft_transport_validate_bounds():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="bechtold_downdraft_entrain_rate"):
        ExperimentConfig(
            bechtold_downdraft_entrain_rate=1e-2).validate_strict()   # > 2e-3
    with pytest.raises(ValueError, match="bechtold_downdraft_detrain_scale_m"):
        ExperimentConfig(
            bechtold_downdraft_detrain_scale_m=5000.0).validate_strict()  # > 3000
    ExperimentConfig(bechtold_downdraft_transport=True,
                     bechtold_downdraft_entrain_rate=3e-4,
                     bechtold_downdraft_detrain_scale_m=500.0).validate_strict()


def test_cloud_inhomogeneity_factor_round_trips():
    """--cloud-inhomogeneity-factor (Cahalan 1994 plane-parallel correction)
    round-trips into ExperimentConfig; default None => CloudConfig default."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--cloud-inhomogeneity-factor", "0.7",
    ]), parser))
    assert cfg.cloud_inhomogeneity_factor == 0.7
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.cloud_inhomogeneity_factor is None


def test_cloud_inhomogeneity_validate_bounds():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="cloud_inhomogeneity_factor"):
        ExperimentConfig(cloud_inhomogeneity_factor=0.1).validate_strict()  # < 0.3
    with pytest.raises(ValueError, match="cloud_inhomogeneity_factor"):
        ExperimentConfig(cloud_inhomogeneity_factor=1.5).validate_strict()  # > 1.0
    ExperimentConfig(cloud_inhomogeneity_factor=0.7).validate_strict()


def test_cloud_optics_inhomogeneity_round_trips_and_threads():
    """--cloud-optics-inhomogeneity / --cloud-fsd round-trip into
    ExperimentConfig and thread into the hot-loop CloudConfig (the two_region
    sub-grid optic); default is 'constant' + None (byte-identical)."""
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--cloud-optics-inhomogeneity", "two_region", "--cloud-fsd", "0.8",
    ]), parser))
    assert cfg.cloud_optics_inhomogeneity == "two_region"
    assert cfg.cloud_fsd == 0.8
    cc = build_cloud_config(
        cfg.cloud_scheme,
        cloud_optics_inhomogeneity=cfg.cloud_optics_inhomogeneity,
        cloud_fsd=cfg.cloud_fsd)
    assert cc.cloud_optics_inhomogeneity == "two_region"
    assert cc.cloud_fsd == 0.8
    # default: 'constant' scheme + None fsd => CloudConfig defaults
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.cloud_optics_inhomogeneity == "constant"
    assert d.cloud_fsd is None
    dcc = build_cloud_config(d.cloud_scheme,
                             cloud_optics_inhomogeneity=d.cloud_optics_inhomogeneity)
    assert dcc.cloud_optics_inhomogeneity == "constant"
    assert dcc.cloud_fsd == 0.75


def test_cloud_optics_inhomogeneity_validate():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="cloud_optics_inhomogeneity"):
        ExperimentConfig(cloud_optics_inhomogeneity="bogus").validate_strict()
    with pytest.raises(ValueError, match="cloud_fsd"):
        ExperimentConfig(cloud_fsd=1.5).validate_strict()   # > 1.0
    ExperimentConfig(cloud_optics_inhomogeneity="two_region",
                     cloud_fsd=0.75).validate_strict()


def test_cloud_saturation_scheme_round_trips_and_threads():
    """--cloud-saturation-scheme round-trips into ExperimentConfig and threads
    into the hot-loop CloudConfig (the cloud-fraction RH saturation curve,
    #1521 ice-saturation fix); 'liquid' = legacy byte-identical, no longer
    the default."""
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--cloud-saturation-scheme", "mixed_phase",
    ]), parser))
    assert cfg.cloud_saturation_scheme == "mixed_phase"
    cc = build_cloud_config(
        cfg.cloud_scheme, saturation_scheme=cfg.cloud_saturation_scheme)
    assert cc.saturation_scheme == "mixed_phase"
    # saying nothing => the field default, which is 'mixed_phase' since
    # 2026-09-17 (the 'liquid' curve made cold cloud impossible: at 230 K /
    # 900 hPa ice-saturated air reads RH 0.662 against rh_crit 0.85).
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.cloud_saturation_scheme == "mixed_phase"
    assert build_cloud_config(
        d.cloud_scheme,
        saturation_scheme=d.cloud_saturation_scheme
    ).saturation_scheme == "mixed_phase"


def test_cloud_saturation_scheme_validate():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="cloud_saturation_scheme"):
        ExperimentConfig(cloud_saturation_scheme="bogus").validate_strict()
    ExperimentConfig(cloud_saturation_scheme="mixed_phase").validate_strict()


def test_cloud_r_eff_scheme_round_trips_threads_and_validates():
    """--cloud-r-eff-scheme / --cloud-icon-reff-hard-limit round-trip into
    ExperimentConfig and thread into the CloudConfig the radiation path builds;
    unset = 'repo' (unchanged radii); an unknown scheme fails validate_strict."""
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    from legoesm.driver.config import ExperimentConfig
    from types import SimpleNamespace
    from legoesm.driver.model_driver import _standalone_cloud_config
    from legoesm.driver.physics_pipeline import PhysicsPipeline
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--cloud-r-eff-scheme", "icon_nwp",
        "--cloud-icon-reff-hard-limit"]), parser))
    assert (cfg.cloud_r_eff_scheme, cfg.cloud_icon_reff_hard_limit) == ("icon_nwp", True)
    # both radiation lanes: the standalone (MPAS / spectral) builder and the FV
    # pipeline's (attributes as build_physics_pipeline sets them)
    pipe = SimpleNamespace(_cloud_r_eff_scheme=cfg.cloud_r_eff_scheme,
                           _cloud_icon_reff_hard_limit=cfg.cloud_icon_reff_hard_limit)
    for cc in (_standalone_cloud_config(cfg, "sundqvist"),
               PhysicsPipeline.resolved_cloud_config(pipe, "sundqvist", False)):
        assert (cc.r_eff_scheme, cc.icon_reff_hard_limit) == ("icon_nwp", True)
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert (d.cloud_r_eff_scheme, d.cloud_icon_reff_hard_limit) == ("repo", False)
    assert build_cloud_config(d.cloud_scheme).r_eff_scheme == "repo"
    with pytest.raises(ValueError, match="cloud_r_eff_scheme"):
        ExperimentConfig(cloud_r_eff_scheme="bogus").validate_strict()
    ExperimentConfig(cloud_r_eff_scheme="icon_nwp").validate_strict()


def test_louis_cloudtop_entrainment_efficiency_flows_to_config():
    """--cloudtop-entrainment-efficiency round-trips (marine-Sc BL-top
    ventilation: thins excess Sc liquid cloud without an evap trade; the
    structural AMIP albedo fix). Single knob: default 0.0 = off."""
    parser = build_arg_parser()
    cfg0 = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg0.louis_cloudtop_entrainment_efficiency == 0.0

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--cloudtop-entrainment-efficiency", "0.35",
    ]), parser))
    assert cfg.louis_cloudtop_entrainment_efficiency == 0.35


def test_louis_cloudtop_entrainment_threads_into_louis_config():
    """The efficiency MUST reach LouisConfig via turbulence_config_for (the
    single source of truth for all dycores) — else it is an inert dead field
    (l_mix lesson). Default 0.0 stays byte-identical (no _replace)."""
    from legoesm.driver.physics_pipeline import turbulence_config_for
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "louis",
        "--cloudtop-entrainment-efficiency", "0.4",
    ]), parser))
    assert turbulence_config_for(cfg).louis.cloudtop_entrainment_efficiency == 0.4

    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "louis",
    ]), parser))
    assert turbulence_config_for(cfg0).louis.cloudtop_entrainment_efficiency == 0.0


def test_louis_cloudtop_entrainment_efficiency_validate_strict():
    """validate_strict rejects an efficiency outside [0, 1] (and NaN/Inf)."""
    from legoesm.driver.config import ExperimentConfig
    for bad in (-0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="louis_cloudtop_entrainment_efficiency"):
            ExperimentConfig(
                louis_cloudtop_entrainment_efficiency=bad).validate_strict()
    for ok in (0.0, 0.2, 1.0):
        ExperimentConfig(louis_cloudtop_entrainment_efficiency=ok).validate_strict()


def test_diagnostic_condensate_scheme_flows_to_config():
    """--diagnostic-condensate-scheme + --adiabatic-lwc-rate round-trip into
    ExperimentConfig (default 'constant' == byte-identical legacy floor)."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.cloud_diagnostic_condensate_scheme == "constant"
    assert cfg_default.cloud_adiabatic_lwc_rate is None

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--clouds", "sundqvist",
        "--diagnostic-condensate-scheme", "adiabatic",
        "--adiabatic-lwc-rate", "2.0e-6",
    ]), parser))
    assert cfg.cloud_diagnostic_condensate_scheme == "adiabatic"
    assert cfg.cloud_adiabatic_lwc_rate == 2.0e-6


def test_diagnostic_condensate_scheme_threads_into_cloud_config():
    """The ExperimentConfig fields thread through the shared build_cloud_config
    into the hot-loop CloudConfig (guards against a dead field)."""
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    cc = build_cloud_config("sundqvist",
                            diagnostic_condensate_scheme="adiabatic",
                            adiabatic_lwc_rate=2.0e-6)
    assert cc.diagnostic_condensate_scheme == "adiabatic"
    assert cc.adiabatic_lwc_rate == 2.0e-6
    # All-None companion call stays byte-identical to the CloudConfig default.
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    assert build_cloud_config("sundqvist") == CloudConfig(scheme="sundqvist")


def test_diagnostic_condensate_scheme_validate_strict():
    """validate_strict rejects an unknown diagnostic-condensate scheme, and
    rejects the adiabatic opt-in on a backend that would silently ignore it."""
    from legoesm.driver.config import DycoreConfig, ExperimentConfig
    for ok in ("constant", "adiabatic"):
        # default dycore is cd-grid + rrtmgp cloud-path radiation => OK
        ExperimentConfig(cloud_scheme="sundqvist", radiation="rrtmgp",
                         cloud_diagnostic_condensate_scheme=ok).validate_strict()
    with pytest.raises(ValueError, match="cloud_diagnostic_condensate_scheme"):
        ExperimentConfig(
            cloud_scheme="sundqvist",
            cloud_diagnostic_condensate_scheme="linear").validate_strict()
    # adiabatic on a genuinely-bypassing backend (spectral / MPAS build
    # RadiationConfig directly) is a HARD error — it would silently run the
    # constant floor there (codex dispatch-hardening).  (validate_strict joins
    # all errors, so the match just needs our substring.)
    for bad_disc in ("spectral", "mpas"):
        with pytest.raises(ValueError, match="bypassing the shared cloud pipeline"):
            ExperimentConfig(
                cloud_scheme="sundqvist", radiation="rrtmgp",
                cloud_diagnostic_condensate_scheme="adiabatic",
                dycore=DycoreConfig(discretization=bad_disc)).validate_strict()
    # A cd-grid ALIAS ('centered' / 'finite_volume') DOES thread the floor via
    # the FV pipeline, so the guard must NOT false-positive block it (the review
    # caught this — run_amip defaults --discretization to 'centered').
    for ok_disc in ("centered", "finite_volume"):
        try:
            ExperimentConfig(
                cloud_scheme="sundqvist", radiation="rrtmgp",
                cloud_diagnostic_condensate_scheme="adiabatic",
                dycore=DycoreConfig(discretization=ok_disc)).validate_strict()
        except ValueError as exc:  # unrelated dycore validation may still raise
            assert "bypassing the shared cloud pipeline" not in str(exc), (
                f"adiabatic must not be guard-blocked on cd-grid alias {ok_disc!r}")
    # Cross-field: adiabatic is a silent no-op without a diagnostic-fraction
    # cloud scheme (sundqvist/xu_randall) AND cloud-path radiation (rrtmgp/rrtmg),
    # so those combinations are HARD errors (codex dispatch-hardening).
    with pytest.raises(ValueError, match="would ignore it"):
        ExperimentConfig(
            cloud_scheme="none",
            cloud_diagnostic_condensate_scheme="adiabatic").validate_strict()
    with pytest.raises(ValueError, match="cloud-path radiation"):
        ExperimentConfig(
            cloud_scheme="sundqvist", radiation="gray",
            cloud_diagnostic_condensate_scheme="adiabatic").validate_strict()


def test_use_clubb_cloud_fraction_rejected_on_spectral_only():
    """use_clubb_cloud_fraction is enforced by build_physics_pipeline (cd-grid)
    and combined.make_physics (MPAS); the spectral standalone path builds
    neither, so validate_strict must reject the opt-in there rather than let
    it silently no-op (audit 2026-07-17 dispatch-hardening).  MPAS became a
    legal lane with the CAM6 cloud-fraction port (cloud_scheme='cam6_clubb')."""
    from legoesm.driver.config import DycoreConfig, ExperimentConfig
    for bad_disc in ("spectral",):
        with pytest.raises(ValueError, match="silently no-op"):
            ExperimentConfig(
                turbulence="clubb", use_clubb_cloud_fraction=True,
                dycore=DycoreConfig(discretization=bad_disc)).validate_strict()
    # cd-grid aliases DO build the pipeline and MPAS builds make_physics, so
    # the guard must not block them (their own turbulence=='clubb' checks
    # still apply).
    for ok_disc in ("centered", "finite_volume", "mpas"):
        try:
            ExperimentConfig(
                turbulence="clubb", use_clubb_cloud_fraction=True,
                dycore=DycoreConfig(discretization=ok_disc)).validate_strict()
        except ValueError as exc:
            assert "silently no-op" not in str(exc), (
                f"clubb-cf must not be guard-blocked on cd-grid alias {ok_disc!r}")


def test_yaml_settable_bools_have_no_switches():
    """#872 sweep: every store_true flag a shipped YAML can set true is now
    BooleanOptionalAction, so a --config that enables it stays CLI-overridable
    (--no-<flag> => False). The old store_true form made a YAML-true value
    permanently un-overridable (no negative form), breaking one-lever A/B legs
    — hit three times on 2026-07-08 alone (#873 converted the first three)."""
    swept = [
        "aerosol_ccn", "clear_sky_diag", "cmip_output", "diurnal_cycle",
        "land_stomatal_beta", "monthly_means", "orbital_insolation",
        "snow_albedo_feedback", "slab_land_active", "dynamic_albedo",
        # amip_sundqvist_latlon24.yaml sets it true (#869) — the filter-off
        # A/B leg needs --no-use-polar-filter (codex: the variant YAML created
        # a fresh instance of exactly this pattern).
        "use_polar_filter",
    ]
    for dest in swept:
        parser = build_arg_parser()
        # Simulate the YAML layer enabling the flag (load_yaml_config applies
        # file values via parser.set_defaults).
        parser.set_defaults(**{dest: True})
        flag = "--no-" + dest.replace("_", "-")
        args = parser.parse_args(["--dataset", "analytical", flag])
        assert getattr(args, dest) is False, (
            f"{flag} must override a YAML-set {dest}=true")
        # And the positive default still holds without the switch.
        args = parser.parse_args(["--dataset", "analytical"])
        assert getattr(args, dest) is True


def test_sundqvist_latlon24_deck_pins_polar_filter():
    """#869: the (historical) Sundqvist lat-lon deck MUST carry the polar filter
    (the 12-day one-variable A/B convicted filter-off: blowup day 1 vs
    COMPLETED) and the filter-enabled dt=600 (pole clamp lifted, ~10x
    throughput, 30-day soak clean). A silent drop of either re-opens the
    day-9/10 blowup."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    cfg_file = _repo_root() / "config" / "amip" / "amip_sundqvist_latlon24.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(cfg_file), parser))
    args = _postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser)
    assert args.use_polar_filter is True
    assert args.dt == 600.0
    assert args.grid_type == "latlon" and args.discretization == "latlon_cgrid"
    assert args.resolution == 24 and args.nlev == 20
    # Physics inherited from the production include (one source of truth),
    # except convection: this lane pins `sbm` (#869) because bechtold
    # re-develops a polar-night temperature runaway that blows the run at day
    # ~47 regardless of every numerics lever, while sbm is stable (95-day soak)
    # and lifts hfls 40->70 (#847).  The cube lane keeps bechtold.
    cfg = build_config_from_args(args)
    # Gravity-wave drag is inherited from the production include, which
    # gained the non-orographic component; this assertion still named the
    # orographic-only spelling and so went red with it.
    assert cfg.convection == "sbm"
    assert cfg.gravity_wave_drag == "mcfarlane+e3sm_cam"
    # UNSET (#929 None sentinel; an explicit 0.0 now means "force legacy
    # no-split", not "unset"): the latlon24 YAML clears the inherited bechtold
    # knob to null, and sbm ignores it (sbm_precip_efficiency is its own knob)
    # — see the convective_precip_efficiency note in amip_sundqvist_latlon24.yaml.
    assert cfg.convective_precip_efficiency is None
    # Repaired 2026-10-14: the lat-lon COLUMN lane, standard 20-level layout,
    # and the pipeline lane's hidden q_v del4 (0.5x the dycore hyperdiffusion
    # at n_lat 24) as the explicit lat-lon smoother.
    assert cfg.dycore.column_lane is True
    assert cfg.grid.sigma_layout == "standard"
    from legoesm.driver.component_factory import compute_diffusion
    from legoesm.grids.factory import create_grid
    # The deck value was recorded on fp32 geometry (1.4e-7 relative from fp64).
    import jax.numpy as jnp
    grid = create_grid("latlon", 24, dtype=jnp.float32)
    hd = compute_diffusion(grid, cfg.dycore).hyperdiff
    assert cfg.latlon_qv_smooth_del4_m4s == pytest.approx(0.5 * hd, rel=1e-12)
    assert cfg.mpas_qv_smooth_del4_m4s == 0.0


def test_enable_tiled_dycore_is_retired():
    """#2775: the tiled C/D-grid lane is retired, so the CLI no longer
    offers --enable-tiled-dycore and validate_strict refuses the field."""
    import pytest
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical", "--enable-tiled-dycore"])
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg.enable_tiled_dycore is False
    cfg.validate_strict()
    with pytest.raises(ValueError, match="enable_tiled_dycore=True is retired"):
        cfg._replace(enable_tiled_dycore=True).validate_strict()


def test_explicit_zero_sic_scale_and_sst_offset_preserved():
    """An explicit ``--sic-scale 0.0`` / ``--sst-offset 0.0`` must reach the
    config as 0.0 — the builder uses ``is not None``, not ``or``, so a
    legitimate no-sea-ice / no-conversion sensitivity value is not silently
    replaced by the fallback default (1.0 / 0.0)."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--sic-scale", "0.0", "--sst-offset", "0.0",
    ]), parser))
    assert cfg.sic_scale == 0.0
    assert cfg.sst_offset == 0.0
    # The default path still yields the fallbacks.
    cfg_def = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_def.sic_scale == 1.0 and cfg_def.sst_offset == 0.0


def test_preset_dataset_defaults_and_override():
    """A preset dataset defaults sic_scale/sst_offset to the preset's own unit
    conversions (cobe SIC is percent -> 0.01), so a bare ``--dataset cobe`` keeps
    correct units without needing --sic-scale. An explicit ``--sic-scale 0`` (a
    no-sea-ice run) still overrides — the value model_driver forwards into the
    preset config, which used to be dropped by ``_replace(path, T_ice)``."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "cobe", "--forcing-path", "/tmp/cobe.nc",
    ]), parser))
    assert cfg.sic_scale == 0.01          # cobe percent -> fraction (preset default)
    assert cfg.sst_offset == 0.0          # cobe already Kelvin
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "cobe", "--forcing-path", "/tmp/cobe.nc", "--sic-scale", "0",
    ]), parser))
    assert cfg0.sic_scale == 0.0          # explicit no-ice override honored


def test_external_ozone_aerosol_require_a_file():
    """``--ozone-forcing external`` / ``--aerosol-forcing external`` without a
    file must fail loudly rather than silently substitute the built-in reference
    climatology (parity with the solar/ghg guards)."""
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--ozone-forcing", "external",
        ]), parser)
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--aerosol-forcing", "external",
        ]), parser)


def test_bechtold_use_ifs_cape_closure_round_trips_and_threads():
    """--bechtold-use-ifs-cape-closure round-trips into ExperimentConfig and
    threads into the hot-loop BechtoldConfig (the PR #1095 oracle deep
    closure); default OFF is byte-identical to the legacy closure and --no-
    turns off a config-file default."""
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-cape-closure",
    ]), parser))
    assert cfg.bechtold_use_ifs_cape_closure is True
    cc = _resolve_convection(cfg)[1]
    assert cc.use_ifs_cape_closure is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    dcc = _resolve_convection(d)[1]
    assert dcc.use_ifs_cape_closure is True     # default ON since 2026-07-16
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--no-bechtold-use-ifs-cape-closure"]), parser))
    assert off.bechtold_use_ifs_cape_closure is False
    occ = _resolve_convection(off)[1]
    assert occ.use_ifs_cape_closure is False    # --no- restores legacy
    assert d.validate_strict() is None


def test_bechtold_use_ifs_cape_closure_survives_amip_round_trip():
    """to_amip_config()/from_amip_config() must carry the closure flag BOTH
    ways (codex: the flat AMIPExperimentConfig filter silently dropped it, so
    a checkpoint restart flipped an explicit selection back to the legacy
    closure)."""
    from legoesm.driver.config import ExperimentConfig
    for flag in (True, False):
        cfg = ExperimentConfig(convection="bechtold",
                               bechtold_use_ifs_cape_closure=flag)
        flat = cfg.to_amip_config()
        assert flat.bechtold_use_ifs_cape_closure is flag
        back = ExperimentConfig.from_amip_config(flat)
        assert back.bechtold_use_ifs_cape_closure is flag


def test_bechtold_use_ifs_cape_closure_legacy_flat_config_gets_default():
    """A legacy flat config object PREDATING the field must resolve to the
    scheme default (True), not silently pin the old closure."""
    from legoesm.driver.config import ExperimentConfig

    flat = ExperimentConfig(convection="bechtold").to_amip_config()

    class _LegacyView:
        """A real flat config with the new field REMOVED (pre-field schema)."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "bechtold_use_ifs_cape_closure":
                raise AttributeError(name)
            return getattr(self._inner, name)

    cfg = ExperimentConfig.from_amip_config(_LegacyView(flat))
    assert cfg.bechtold_use_ifs_cape_closure is True


def test_bechtold_use_ifs_ascent_round_trips_and_threads():
    """--bechtold-use-ifs-ascent reaches the hot-loop BechtoldConfig, survives
    the AMIP flat round-trip, and the resolved default leaf passes the faithful
    path's own guard (only its run-set fields may differ from default)."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    from legoesm.atmosphere.physics.convection._ifs_faithful import _check_config
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-ascent"]), parser))
    assert on.bechtold_use_ifs_ascent is True
    leaf = _resolve_convection(on)[1]
    assert leaf.use_ifs_ascent is True
    _check_config(leaf._replace(dx_m=1.0e5))
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert _resolve_convection(off)[1].use_ifs_ascent is False
    for flag in (True, False):
        cfg = ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=flag)
        assert ExperimentConfig.from_amip_config(
            cfg.to_amip_config()).bechtold_use_ifs_ascent is flag


def test_bechtold_ifs_variant_round_trips_and_threads():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection

    parser = build_arg_parser()
    common = ["--dataset", "analytical", "--convection", "bechtold",
              "--bechtold-use-ifs-ascent"]
    for expected, args in (("openifs", common),
                           ("icon", [*common, "--bechtold-ifs-variant", "icon"])):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args(args), parser))
        assert cfg.bechtold_ifs_variant == expected
        assert cfg.to_amip_config().bechtold_ifs_variant == expected
        back = ExperimentConfig.from_amip_config(cfg.to_amip_config())
        assert _resolve_convection(back)[1].ifs_variant == expected
    with pytest.raises(SystemExit):
        parser.parse_args([*common, "--bechtold-ifs-variant", "invalid"])


def test_bechtold_use_ifs_subcloud_evap_round_trips_and_threads():
    """--bechtold-use-ifs-subcloud-evap round-trips into ExperimentConfig,
    survives the flat-AMIP serialization both ways, and threads into the
    hot-loop BechtoldConfig; default OFF (legacy byte-identical)."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-subcloud-evap",
    ]), parser))
    assert cfg.bechtold_use_ifs_subcloud_evap is True
    assert _resolve_convection(cfg)[1].use_ifs_subcloud_evap is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_use_ifs_subcloud_evap is True   # default ON 2026-07-16
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--no-bechtold-use-ifs-subcloud-evap"]), parser))
    assert off.bechtold_use_ifs_subcloud_evap is False
    assert _resolve_convection(off)[1].use_ifs_subcloud_evap is False
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold",
                             bechtold_use_ifs_subcloud_evap=flag)
        flat = e.to_amip_config()
        assert flat.bechtold_use_ifs_subcloud_evap is flag
        assert ExperimentConfig.from_amip_config(
            flat).bechtold_use_ifs_subcloud_evap is flag


def test_bechtold_use_ifs_inplume_precip_round_trips_and_threads():
    """--bechtold-use-ifs-inplume-precip round-trips into ExperimentConfig,
    survives the flat-AMIP serialization both ways, threads into the hot-loop
    BechtoldConfig; default OFF (legacy byte-identical)."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-inplume-precip",
    ]), parser))
    assert cfg.bechtold_use_ifs_inplume_precip is True
    assert _resolve_convection(cfg)[1].use_ifs_inplume_precip is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_use_ifs_inplume_precip is True   # default ON 2026-07-16
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--no-bechtold-use-ifs-inplume-precip"]), parser))
    assert off.bechtold_use_ifs_inplume_precip is False
    assert _resolve_convection(off)[1].use_ifs_inplume_precip is False
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold",
                             bechtold_use_ifs_inplume_precip=flag)
        flat = e.to_amip_config()
        assert flat.bechtold_use_ifs_inplume_precip is flag
        assert ExperimentConfig.from_amip_config(
            flat).bechtold_use_ifs_inplume_precip is flag


def test_bechtold_dx_m_round_trips_and_threads():
    """--bechtold-dx-m round-trips (CLI -> ExperimentConfig -> flat AMIP ->
    BechtoldConfig); default 0 = legacy."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-dx-m", "417000",
    ]), parser))
    assert cfg.bechtold_dx_m == 417000.0
    assert _resolve_convection(cfg)[1].dx_m == 417000.0
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_dx_m == 0.0
    flat = ExperimentConfig(convection="bechtold",
                            bechtold_dx_m=123456.0).to_amip_config()
    assert flat.bechtold_dx_m == 123456.0
    assert ExperimentConfig.from_amip_config(flat).bechtold_dx_m == 123456.0


def test_bechtold_use_ifs_downdraft_round_trips_and_threads():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-downdraft"]), parser))
    assert cfg.bechtold_use_ifs_downdraft is True
    assert _resolve_convection(cfg)[1].use_ifs_downdraft is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_use_ifs_downdraft is True  # flipped 2026-07-17
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold",
                             bechtold_use_ifs_downdraft=flag)
        flat = e.to_amip_config()
        assert flat.bechtold_use_ifs_downdraft is flag
        assert ExperimentConfig.from_amip_config(
            flat).bechtold_use_ifs_downdraft is flag


def test_bechtold_use_ifs_shallow_closure_round_trips_and_threads():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-shallow-closure"]), parser))
    assert cfg.bechtold_use_ifs_shallow_closure is True
    assert _resolve_convection(cfg)[1].use_ifs_shallow_closure is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_use_ifs_shallow_closure is False
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold",
                             bechtold_use_ifs_shallow_closure=flag)
        flat = e.to_amip_config()
        assert flat.bechtold_use_ifs_shallow_closure is flag
        assert ExperimentConfig.from_amip_config(
            flat).bechtold_use_ifs_shallow_closure is flag


def test_bechtold_capdcycl_and_land_rhebc_round_trip():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-capdcycl", "--bechtold-use-ifs-land-rhebc"]),
        parser))
    cc = _resolve_convection(cfg)[1]
    assert cc.use_ifs_capdcycl is True and cc.use_ifs_land_rhebc is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    dcc = _resolve_convection(d)[1]
    assert dcc.use_ifs_capdcycl is True and dcc.use_ifs_land_rhebc is True  # flipped 2026-07-17
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold",
                             bechtold_use_ifs_capdcycl=flag,
                             bechtold_use_ifs_land_rhebc=flag)
        flat = e.to_amip_config()
        back = ExperimentConfig.from_amip_config(flat)
        assert back.bechtold_use_ifs_capdcycl is flag
        assert back.bechtold_use_ifs_land_rhebc is flag


def test_bechtold_ifs_ascent_and_shallow_nosupply_round_trip():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_use_ifs_ascent is False
    assert d.bechtold_ifs_shallow_nosupply == "zero"
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-ascent",
        "--bechtold-ifs-shallow-nosupply", "first_guess"]), parser))
    cc = _resolve_convection(cfg)[1]
    assert cc.use_ifs_ascent is True and cc.ifs_shallow_nosupply == "first_guess"
    with pytest.raises(SystemExit):
        parser.parse_args(["--bechtold-ifs-shallow-nosupply", "typo"])
    for flag, mode in ((True, "first_guess"), (False, "zero")):
        e = ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=flag,
                             bechtold_ifs_shallow_nosupply=mode)
        back = ExperimentConfig.from_amip_config(e.to_amip_config())
        assert back.bechtold_use_ifs_ascent is flag
        assert back.bechtold_ifs_shallow_nosupply == mode
    bad = ExperimentConfig(convection="bechtold", bechtold_ifs_shallow_nosupply="typo")
    with pytest.raises(ValueError, match="bechtold_ifs_shallow_nosupply"):
        bad.validate_strict()

def test_bechtold_ifs_hard_switches_round_trip():
    """#2281: the faithful chain's smooth/exact switch selection reaches
    BechtoldConfig from the CLI and survives the AMIP config round trip."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--convection", "bechtold", "--bechtold-use-ifs-ascent"]
    d = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert d.bechtold_ifs_hard_switches is False
    assert _resolve_convection(d)[1].ifs_hard_switches is False
    h = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--bechtold-ifs-hard-switches"]), parser))
    assert _resolve_convection(h)[1].ifs_hard_switches is True
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=True,
                             bechtold_ifs_hard_switches=flag)
        back = ExperimentConfig.from_amip_config(e.to_amip_config())
        assert back.bechtold_ifs_hard_switches is flag


def test_bechtold_ifs_enthalpy_correction_round_trip():
    """#2571: the faithful chain's LMFENTHCONS correction form (default "exact",
    owner 2026-11-26) reaches BechtoldConfig from the CLI, survives the AMIP
    config round trip, and an unknown form fails validate_strict."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--convection", "bechtold", "--bechtold-use-ifs-ascent"]
    d = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert d.bechtold_ifs_enthalpy_correction == "exact"
    assert _resolve_convection(d)[1].ifs_enthalpy_correction == "exact"
    for mode in ("openifs", "off"):
        h = build_config_from_args(_postprocess_args(parser.parse_args(
            base + ["--bechtold-ifs-enthalpy-correction", mode]), parser))
        assert _resolve_convection(h)[1].ifs_enthalpy_correction == mode
    for mode in ("exact", "openifs", "off"):
        e = ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=True,
                             bechtold_ifs_enthalpy_correction=mode)
        back = ExperimentConfig.from_amip_config(e.to_amip_config())
        assert back.bechtold_ifs_enthalpy_correction == mode
    bad = ExperimentConfig(convection="bechtold", bechtold_ifs_enthalpy_correction="typo")
    with pytest.raises(ValueError, match="bechtold_ifs_enthalpy_correction"):
        bad.validate_strict()


def test_bechtold_ifs_openifs_cloud_top_fixer_round_trip():
    """#2594: the faithful chain's cloud-top fixer selection (default the
    corrected one) reaches BechtoldConfig from the CLI and survives the AMIP
    config round trip."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--convection", "bechtold", "--bechtold-use-ifs-ascent"]
    d = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert d.bechtold_ifs_openifs_cloud_top_fixer is False
    assert _resolve_convection(d)[1].ifs_openifs_cloud_top_fixer is False
    h = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--bechtold-ifs-openifs-cloud-top-fixer"]), parser))
    assert _resolve_convection(h)[1].ifs_openifs_cloud_top_fixer is True
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold", bechtold_use_ifs_ascent=True,
                             bechtold_ifs_openifs_cloud_top_fixer=flag)
        back = ExperimentConfig.from_amip_config(e.to_amip_config())
        assert back.bechtold_ifs_openifs_cloud_top_fixer is flag


def test_bechtold_use_ifs_snow_melt_round_trip():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-use-ifs-snow-melt"]), parser))
    assert _resolve_convection(cfg)[1].use_ifs_snow_melt is True
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert _resolve_convection(d)[1].use_ifs_snow_melt is True  # flipped 2026-07-17
    for flag in (True, False):
        e = ExperimentConfig(convection="bechtold",
                             bechtold_use_ifs_snow_melt=flag)
        assert ExperimentConfig.from_amip_config(
            e.to_amip_config()).bechtold_use_ifs_snow_melt is flag


def test_ml_parameterization_requires_checkpoint_and_stats():
    """``--physics-parameterization ml`` without checkpoint+stats must fail at
    parse time (the guard used to be dead code inside the --evaluate branch,
    unreachable after its parser.error — audit 2026-07-17)."""
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical",
            "--physics-parameterization", "ml",
            "--convection", "mass_flux", "--turbulence", "louis",
        ]), parser)
    # With both assets the guard passes.
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--physics-parameterization", "ml",
        "--convection", "mass_flux", "--turbulence", "louis",
        "--physics-parameterization-checkpoint", "/tmp/ckpt.eqx",
        "--physics-parameterization-stats", "/tmp/stats.npz",
    ]), parser)
    assert args.physics_parameterization == "ml"


def test_truncation_conflicting_grid_or_discretization_errors():
    """--truncation with an explicitly conflicting --grid-type/--discretization
    must be a hard error, not a silent switch to gaussian/spectral (the one
    silent grid fallback in the driver — audit 2026-07-17). The argparse
    defaults (cubed_sphere/centered) are still coerced."""
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--truncation", "42",
            "--grid-type", "latlon",
        ]), parser)
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--truncation", "42",
            "--discretization", "mpas",
        ]), parser)
    # An explicit value EQUAL to the production default also conflicts (the
    # None-sentinel default makes it distinguishable from unset).
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--truncation", "42",
            "--grid-type", "cubed_sphere",
        ]), parser)
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--discretization", "spectral",
            "--grid-type", "latlon",
        ]), parser)
    # Bare --truncation still auto-configures the spectral pair.
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--truncation", "42",
    ]), parser)
    assert args.grid_type == "gaussian"
    assert args.discretization == "spectral"
    assert args.resolution == 42
    # Explicit-but-agreeing choices also pass.
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--truncation", "42",
        "--grid-type", "gaussian", "--discretization", "spectral",
    ]), parser)
    assert args.grid_type == "gaussian"
    # Bare defaults resolve to the production pair.
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]),
                             parser)
    assert args.grid_type == "cubed_sphere"
    assert args.discretization == "fv3_duo"


def test_explicit_zero_p_top_and_stretching_survive():
    """An explicit ``--p-top 0``/``--stretching 0`` must reach GridConfig
    instead of being swallowed by an ``or``-default (so validate_strict can
    reject it loudly); the bare default still yields 200.0/2.0."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--p-top", "0", "--stretching", "0",
    ]), parser))
    assert cfg.grid.p_top_Pa == 0.0
    assert cfg.grid.stretching == 0.0
    cfg_def = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_def.grid.p_top_Pa == 200.0
    assert cfg_def.grid.stretching == 2.0


def test_restart_still_requires_forcing_path_for_real_data():
    """--restart-from does NOT exempt --forcing-path for a real dataset: forcing
    is not in the checkpoint and setup() loads it before the checkpoint, so the
    old exemption only deferred the failure to a confusing deep error
    (audit 2026-07-17)."""
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        _postprocess_args(parser.parse_args([
            "--dataset", "custom", "--restart-from", "/tmp/ckpt.zarr",
        ]), parser)
    # analytical needs no forcing file even on restart.
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--restart-from", "/tmp/ckpt.zarr",
    ]), parser)
    assert args.restart_from == "/tmp/ckpt.zarr"
    # real dataset WITH a forcing path is fine.
    args = _postprocess_args(parser.parse_args([
        "--dataset", "custom", "--restart-from", "/tmp/ckpt.zarr",
        "--forcing-path", "/tmp/sst.nc",
    ]), parser)
    assert args.forcing_path == "/tmp/sst.nc"


def test_voronoi_default_discretization_is_mpas():
    """2026-07-21 audit: bare --grid-type voronoi must resolve the only
    supported discretization ('mpas'), not the generic 'centered' default that
    dies at the dycore factory on (hydrostatic, centered, mpas)."""
    p = build_arg_parser()
    for grid in ("voronoi", "icosahedral", "mpas_voronoi", "mpas"):
        args = _postprocess_args(p.parse_args(["--grid-type", grid]), p)
        assert args.discretization == "mpas", (
            f"--grid-type {grid} resolved discretization "
            f"{args.discretization!r}, expected 'mpas'")


def test_build_config_resolves_voronoi_discretization_without_postprocess():
    """A caller that builds a config WITHOUT _postprocess_args (codex r2)
    must still get the per-grid default, not the None-sentinel 'centered'."""
    p = build_arg_parser()
    args = p.parse_args(["--grid-type", "voronoi"])
    cfg = build_config_from_args(args)
    assert cfg.dycore.discretization == "mpas"


def test_truncation_only_triggers_spectral_fallback():
    """--truncation N without --discretization spectral must still fall back
    off prognostic schemes (postprocess resolves discretization='spectral'
    BEFORE the fallback runs; the old order made this a silent no-op)."""
    p = build_arg_parser()
    argv = ["--truncation", "21"]
    args = _postprocess_args(p.parse_args(argv), p)
    assert args.discretization == "spectral"
    args = _apply_spectral_scheme_fallback(args, argv, p)
    assert args.convection == "sbm"
    assert args.gravity_wave_drag == "rayleigh"


def test_spectral_fallback_rejects_dependent_option_silent_noop():
    """--truncation 21 --convective-precip-efficiency 0.5: the fallback would
    downgrade convection to sbm, silently ignoring the mass-flux-only option;
    it must error instead of accept-then-ignore (codex r2)."""
    p = build_arg_parser()
    argv = ["--truncation", "21", "--convective-precip-efficiency", "0.5"]
    # (the default convection, tiedtke, now refuses the knob already in
    # _postprocess_args; either refusal is the required loud error)
    with pytest.raises(SystemExit):
        args = _postprocess_args(p.parse_args(argv), p)
        _apply_spectral_scheme_fallback(args, argv, p)


def test_hard_sat_override_flags_flow_to_config():
    """--hard-sat-adjust-threshold / --hard-sat-max-heating-k round-trip onto
    the ExperimentConfig flat scalars (day-137 summer-regime drain tuning);
    defaults None keep the per-scheme __param_spec__ values."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.hard_sat_adjust_threshold is None
    assert cfg_default.hard_sat_max_heating_K is None

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--hard-saturation-adjustment",
        "--hard-sat-adjust-threshold", "1.2",
        "--hard-sat-max-heating-k", "10.0",
    ]), parser))
    assert cfg.hard_sat_adjust_threshold == 1.2
    assert cfg.hard_sat_max_heating_K == 10.0
    cfg.validate_strict()


def test_hard_sat_override_without_gate_is_refused():
    """An override without --hard-saturation-adjustment would be silently
    inert (the floats are only read where the boolean gate fires) —
    validate_strict must refuse it."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--hard-sat-max-heating-k", "10.0",
    ]), parser))
    with pytest.raises(ValueError, match="hard_sat_max_heating_K"):
        cfg.validate_strict()


def test_hard_sat_override_bounds_enforced():
    """Out-of-spec-bounds overrides are refused (threshold (1,2) /
    heating (0.5,50) per the warm-rain __param_spec__)."""
    parser = build_arg_parser()
    for flags, match in (
            (["--hard-sat-adjust-threshold", "0.9"], "hard_sat_adjust_threshold"),
            (["--hard-sat-max-heating-k", "100.0"], "hard_sat_max_heating_K")):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--microphysics", "morrison",
            "--hard-saturation-adjustment", *flags,
        ]), parser))
        with pytest.raises(ValueError, match=match):
            cfg.validate_strict()


def test_hard_saturation_adjustment_requires_a_guarded_scheme():
    """--hard-saturation-adjustment with a scheme that does NOT carry the guard
    is silently inert at runtime (_resolve_microphysics / the MPAS post-step
    drain early-return before the flag is read) — validate_strict must refuse
    it (codex F3).

    The negative set includes sundqvist since its condensation became the ccpp
    zhaocarr_gscond port (#2434), which has no guard. sdm and fast_sbm
    are exempt on purpose (they integrate the super-saturation relaxation /
    droplet growth law explicitly — see config.HARD_SAT_GUARD_EXEMPT), and
    'none' has no scheme function at all."""
    from legoesm.atmosphere.physics.microphysics.config import (
        HARD_SAT_GUARD_EXEMPT,
    )
    parser = build_arg_parser()
    assert set(HARD_SAT_GUARD_EXEMPT) == {"sdm", "fast_sbm", "none", "kessler",
                                          "seifert_beheng", "thompson", "thompson_aerosol",
                                          "ifs_cloudsc", "sundqvist",
                                          "icon_graupel", "icon_cloudice", "icon_cloudice2mom", "icon_aes_graupel"}
    for micro in sorted(HARD_SAT_GUARD_EXEMPT):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--microphysics", micro,
            "--hard-saturation-adjustment",
        ]), parser))
        with pytest.raises(ValueError, match="carrying the guard"):
            cfg.validate_strict()


def test_hard_saturation_adjustment_accepted_by_every_guarded_scheme():
    """The complement, so the test above cannot pass vacuously by
    validate_strict rejecting everything: --hard-saturation-adjustment must be
    ACCEPTED for every guarded scheme run_amip exposes."""
    from legoesm.atmosphere.physics.microphysics.config import (
        HARD_SAT_GUARD_SCHEMES,
    )
    parser = build_arg_parser()
    exposed = [s for s in HARD_SAT_GUARD_SCHEMES
               if s in {"morrison", "p3"}]
    assert len(exposed) == 2, exposed
    for micro in exposed:
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--microphysics", micro,
            "--hard-saturation-adjustment",
        ]), parser))
        cfg.validate_strict()   # must NOT raise


def test_morrison_flavor_round_trips():
    """--morrison-flavor sam round-trips into ExperimentConfig; default mg."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--morrison-flavor", "sam",
    ]), parser))
    assert cfg.morrison_flavor == "sam"
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.morrison_flavor == "mg"


def test_morrison_ice_snow_d_auto_round_trips():
    """--morrison-ice-snow-d-auto (and the deck key) reach ExperimentConfig;
    default unset (None = the flavor's DCS)."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--microphysics", "morrison",
        "--morrison-ice-snow-d-auto", "3.0e-4",
    ]), parser))
    assert cfg.morrison_ice_snow_d_auto == 3.0e-4
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.morrison_ice_snow_d_auto is None


def test_morrison_flavor_yaml_route():
    """--config YAML route (keys become parser defaults): morrison_flavor: sam
    must reach ExperimentConfig, and an explicit CLI flag must still win."""
    parser = build_arg_parser()
    parser.set_defaults(morrison_flavor="sam", microphysics="morrison")
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg.morrison_flavor == "sam"
    cfg_cli = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--morrison-flavor", "mg",
    ]), parser))
    assert cfg_cli.morrison_flavor == "mg"


def test_bechtold_rprcon_dnoprc_thread_and_validate():
    """bechtold_rprcon / bechtold_dnoprc (IFS in-plume conversion constants,
    the anvil-source levers) thread into the hot-loop BechtoldConfig on BOTH
    resolvers; defaults byte-identical; validate_strict bounds enforced."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import (
        _resolve_convection,
        convection_config_for,
    )
    cfg = ExperimentConfig(convection="bechtold", bechtold_rprcon=5.0e-3,
                           bechtold_dnoprc=1.0e-4)
    leaf = _resolve_convection(cfg)[1]
    assert (leaf.rprcon, leaf.dnoprc) == (5.0e-3, 1.0e-4)
    cc = convection_config_for(cfg)
    assert (cc.bechtold.rprcon, cc.bechtold.dnoprc) == (5.0e-3, 1.0e-4)
    d = _resolve_convection(ExperimentConfig(convection="bechtold"))[1]
    assert (d.rprcon, d.dnoprc) == (1.4e-3, 3.0e-4)
    with pytest.raises(ValueError, match="bechtold_rprcon"):
        ExperimentConfig(bechtold_rprcon=1.0).validate_strict()
    with pytest.raises(ValueError, match="bechtold_dnoprc"):
        ExperimentConfig(bechtold_dnoprc=1.0e-2).validate_strict()


def test_bechtold_epsilon_deep_delta_deep_thread_and_validate():
    """bechtold_epsilon_deep / bechtold_delta_deep (the IFS deep plume-mixing
    rates) thread into the hot-loop BechtoldConfig on BOTH resolvers; defaults
    byte-identical; validate_strict bounds enforced.  Before this wiring the
    deep entrainment rate could not be set from any MIP driver at all, and the
    param spec excluded it on the false ground that the in-scheme (1.3-RH)
    height factor made it "not a constant tunable" -- that factor MULTIPLIES
    the base rate, exactly as it does for delta_deep, which was always tunable.
    """
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import (
        _resolve_convection,
        convection_config_for,
    )
    cfg = ExperimentConfig(convection="bechtold", bechtold_epsilon_deep=4.0e-3,
                           bechtold_delta_deep=2.0e-4)
    leaf = _resolve_convection(cfg)[1]
    assert (leaf.epsilon_deep, leaf.delta_deep) == (4.0e-3, 2.0e-4)
    cc = convection_config_for(cfg)
    assert (cc.bechtold.epsilon_deep, cc.bechtold.delta_deep) == (4.0e-3, 2.0e-4)
    d = _resolve_convection(ExperimentConfig(convection="bechtold"))[1]
    assert (d.epsilon_deep, d.delta_deep) == (1.75e-3, 0.75e-4)
    with pytest.raises(ValueError, match="bechtold_epsilon_deep"):
        ExperimentConfig(bechtold_epsilon_deep=1.0).validate_strict()
    with pytest.raises(ValueError, match="bechtold_delta_deep"):
        ExperimentConfig(bechtold_delta_deep=1.0e-2).validate_strict()


def test_bechtold_mixing_rates_are_settable_from_a_params_file():
    """The --params route, not just the constructor.

    Deleting either scalar-map entry leaves the constructor test above green
    while making the knob unreachable from every driver, which is the exact
    state this wiring was written to end.
    """
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import convection_config_for
    from legoesm.driver.run_config_yaml import (
        apply_params_to_config,
        build_atm_scalar_param_map,
    )
    m = build_atm_scalar_param_map()
    base = ExperimentConfig(convection="bechtold")
    cfg = apply_params_to_config(
        base, {"atm.conv.BechtoldConfig.epsilon_deep": 3.0e-3,
               "atm.conv.BechtoldConfig.delta_deep": 3.0e-5},
        scalar_param_map=m)
    leaf = convection_config_for(cfg).bechtold
    assert (leaf.epsilon_deep, leaf.delta_deep) == (3.0e-3, 3.0e-5)
    with pytest.raises(SystemExit):
        apply_params_to_config(
            base, {"atm.conv.BechtoldConfig.epsilon_deep": 1.0},
            scalar_param_map=m)


def test_amip_round_trip_keeps_the_tuned_convection_scalars():
    """A legacy-format restart must not silently reset a TUNED convection knob.

    The legacy flat schema is a deliberate SUBSET of ExperimentConfig -- some
    140 fields are outside it by design -- so this is not a claim that nothing
    is dropped. It pins the convection scalars the AMIP campaign actually sets
    on its arms, which before 2026-08-13 were dropped: a run restarted from a
    legacy checkpoint quietly continued on defaults, which would have surfaced
    as "the knob does nothing" rather than as an error.

    Codex, reviewing the first version of this test, showed that a
    prefix-based "every convection scalar" assertion was false -- e.g.
    ``sbm_T_min_convect`` is dropped too. Widening the flat schema to satisfy
    that claim is a separate change; this test states only what it checks.
    """
    from legoesm.driver.config import ExperimentConfig
    from legoesm.forcing.amip_config import AMIPExperimentConfig

    tuned = {
        "bechtold_epsilon_deep": 3.0e-3,
        "bechtold_delta_deep": 3.0e-5,
        "bechtold_rprcon": 5.0e-3,
        "bechtold_dnoprc": 1.0e-4,
        "bechtold_downdraft_entrain_rate": 5.0e-4,
        "bechtold_downdraft_detrain_scale_m": 900.0,
        "convective_precip_efficiency": 0.6,
        "autoconv_q_c_crit": 3.0e-4,
    }
    missing = sorted(k for k in tuned
                     if k not in AMIPExperimentConfig._fields)
    assert not missing, f"campaign-tuned knobs absent from the flat schema: {missing}"

    cfg = ExperimentConfig(convection="bechtold", **tuned)
    back = ExperimentConfig.from_amip_config(cfg.to_amip_config())
    for k, v in tuned.items():
        assert getattr(back, k) == v, f"{k} reset by the AMIP round-trip"


def test_inplume_conversion_responds_to_rprcon():
    """Non-vacuity: the in-plume conversion must produce MORE precip at
    higher rprcon and at lower dnoprc on a moist synthetic plume profile —
    the knob the 2026-07-27 anvil campaign tunes.  Guards against the
    silent-constant regression (the fn ignoring its new args)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.convection.bechtold import (
        _ifs_inplume_precip_conversion,
    )

    ncol, nlev = 2, 12
    z = jnp.linspace(12000.0, 200.0, nlev)[None, :].repeat(ncol, 0)
    # Condensate just above the precip-onset threshold: the conversion is
    # RATE-limited there (a saturated profile compresses the rprcon response
    # into the Sundqvist exp plateau and the test goes vacuous).
    q_c_u = jnp.full((ncol, nlev), 5.0e-4)
    T_u = jnp.linspace(210.0, 295.0, nlev)[None, :].repeat(ncol, 0)  # noqa: N806 (T = temperature, domain convention)
    eps = jnp.full((ncol, nlev), 1.0e-4)
    ke = jnp.full((ncol, nlev), 2.0)

    def total_precip(rprcon, dnoprc):
        _, pf = _ifs_inplume_precip_conversion(
            q_c_u, T_u, z, eps, ke, rprcon=rprcon, dnoprc=dnoprc)
        return float(jnp.sum(pf))

    base = total_precip(1.4e-3, 3.0e-4)
    assert total_precip(5.6e-3, 3.0e-4) > base * 1.05
    assert total_precip(1.4e-3, 1.0e-4) > base


def test_mpas_vert_advection_scheme_flag_flows_to_config():
    """--mpas-vert-advection-scheme round-trips into DycoreConfig and is
    rejected outside the MPAS sigma lane rather than running silently inert.

    Default "sb" (since 2026-11-28) = the conservative Simmons-Burridge
    flux form; "upwind" is the first-order donor cell; "van_leer" is the monotone 2nd-order TVD option that removes the
    K_sigma = |sigma_dot|*dsigma/2 implicit diffusion measured at +0.822 K/day
    at the tropical UTLS (91.4 hPa, cldF_fsd, N=37)."""
    parser = build_arg_parser()
    mpas = ["--dataset", "analytical", "--grid-type", "voronoi",
            "--discretization", "mpas", "--vertical-coord", "sigma"]

    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(mpas), parser))
    assert cfg_default.dycore.mpas_vert_advection_scheme == "sb"
    cfg_default.validate_strict()

    cfg_vl = build_config_from_args(_postprocess_args(parser.parse_args(
        mpas + ["--mpas-vert-advection-scheme", "van_leer"]), parser))
    assert cfg_vl.dycore.mpas_vert_advection_scheme == "van_leer"
    cfg_vl.validate_strict()

    # argparse choices reject a typo before anything else runs.
    with pytest.raises(SystemExit):
        parser.parse_args(mpas + ["--mpas-vert-advection-scheme", "vanleer"])

    # hybrid coordinate -> the operator is not wired there -> refuse.
    cfg_hyb = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--grid-type", "voronoi",
         "--discretization", "mpas", "--vertical-coord", "hybrid",
         "--mpas-vert-advection-scheme", "van_leer"]), parser))
    with pytest.raises(ValueError, match="sigma vertical coordinate only"):
        cfg_hyb.validate_strict()


def test_fv3_duo_discretization_flows_to_config():
    """--discretization fv3_duo round-trips into DycoreConfig and passes
    validate_strict (slice 1: dry, physics-off, fp64, nlev in {5, 10}).

    The dry-stack flags mirror what the fv3_duo component-factory branch
    requires; the branch's own refusals (physics on, fp32, bad nlev) are
    covered by tests/atmosphere/hydrostatic/unit/test_fv3_duo_dynamics.py.
    """
    parser = build_arg_parser()
    argv = ["--dataset", "analytical", "--grid-type", "cubed_sphere",
            "--discretization", "fv3_duo", "--resolution", "12",
            "--nlev", "5", "--precision", "fp64",
            "--radiation", "none", "--convection", "none",
            "--microphysics", "none", "--turbulence", "none",
            "--gravity-wave-drag", "none", "--allow-disabled-physics"]
    args = _postprocess_args(parser.parse_args(argv), parser)
    # the disabled-physics gate accepts the stack with the explicit opt-in
    _require_full_physics_for_amip(args, parser)
    cfg = build_config_from_args(args)
    assert cfg.dycore.discretization == "fv3_duo"
    assert cfg.grid.grid_type == "cubed_sphere"
    assert cfg.grid.nlev == 5
    assert cfg.precision == "fp64"
    cfg.validate_strict()

    # The factory's DEFAULT-DENY wall must accept a stock CLI-built duo
    # config — an argparse default drifting off the ExperimentConfig
    # default would otherwise refuse EVERY run_amip fv3_duo launch.
    from legoesm.driver.component_factory import (
        _refuse_fv3_duo_non_default,
    )
    _refuse_fv3_duo_non_default(cfg)

    # argparse rejects a typo before anything else runs.
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical",
                           "--discretization", "fv3duo"])


def test_cmip_resolution_deg_round_trips():
    """--cmip-resolution-deg reaches OutputConfig; default unchanged.

    The CMOR output grid must track the mesh: a refined run written at the
    5-degree default throws the refinement away, and the tropical rain band --
    one to two cells wide -- cannot be scored at all. Before this flag the
    field was reachable from no driver.
    """
    from scripts.run import run_amip
    from legoesm.driver.config import OutputConfig

    p = run_amip.build_arg_parser()
    a = p.parse_args(["--cmip-resolution-deg", "2.5"])
    assert a.cmip_resolution_deg == 2.5
    assert p.parse_args([]).cmip_resolution_deg == OutputConfig().cmip_resolution_deg


def test_capdcycl_land_tau_scale_reaches_the_kernel_and_defaults_to_ifs():
    """The land diurnal-CAPE timescale is a knob, not just an on/off flag.

    The flag disables the diurnal subtraction over BOTH surfaces; this scales
    only the land branch, which is the one whose IFS value assumes a ~10 km
    mesh. 1.0 must reproduce the flag-on behaviour exactly, or every run in the
    campaign so far changes meaning.
    """
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import convection_config_for
    from legoesm.driver.run_config_yaml import (
        apply_params_to_config,
        build_atm_scalar_param_map,
    )
    assert convection_config_for(
        ExperimentConfig(convection="bechtold")).bechtold.capdcycl_land_tau_scale == 1.0
    cfg = apply_params_to_config(
        ExperimentConfig(convection="bechtold"),
        {"atm.conv.BechtoldConfig.capdcycl_land_tau_scale": 0.25},
        scalar_param_map=build_atm_scalar_param_map())
    assert convection_config_for(cfg).bechtold.capdcycl_land_tau_scale == 0.25
    with pytest.raises(ValueError, match="capdcycl_land_tau_scale"):
        ExperimentConfig(bechtold_capdcycl_land_tau_scale=5.0).validate_strict()


def test_sub_daily_diag_days_round_trips_and_never_disables_the_check():
    """A blow-up is reported at the first DIAGNOSTIC SAMPLE, not the first bad
    step, so the cadence bounds how precisely a failure can be located in time.
    An integer-only cadence pinned that bound at one simulated day.  Sub-daily
    values must survive the CLI, reach the config, and — critically — must never
    round down to a zero-step interval, which every guard in the run loop reads
    as "diagnostics disabled" and would silently turn the blow-up check OFF.

    The step arithmetic is exercised through the PRODUCTION helper the run loops
    call, not a copy of it: a local re-implementation would keep passing if the
    real cadence lost its floor.
    """
    from legoesm.driver.diagnostics import diagnostic_interval_steps

    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--diag-days", "0.01",
    ]), parser))
    assert cfg.output.diag_days == pytest.approx(0.01)

    # At the production MPAS timestep: 0.01 d = 11.5 steps -> 11, and a cadence
    # far below one step floors to 1 rather than collapsing to "off".
    assert diagnostic_interval_steps(0.01, 75.0, 999) == 11
    assert diagnostic_interval_steps(1e-6, 75.0, 999) == 1, \
        "a fine cadence silently disabled the blow-up check"
    assert diagnostic_interval_steps(1.0, 75.0, 999) == 1152
    # The "no periodic cadence" sentinel still yields the caller's fallback.
    assert diagnostic_interval_steps(0.0, 75.0, 999) == 999
    # A non-finite cadence is refused, not silently reinterpreted.
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="diag_days"):
            diagnostic_interval_steps(bad, 75.0, 999)

    # The integer default is unchanged.
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.output.diag_days == pytest.approx(5.0)


_FV3_DUO_ARGV = ["--dataset", "analytical", "--grid-type", "cubed_sphere",
                 "--discretization", "fv3_duo", "--resolution", "12",
                 "--nlev", "5", "--precision", "fp64",
                 "--radiation", "none", "--convection", "none",
                 "--microphysics", "none", "--turbulence", "none",
                 "--gravity-wave-drag", "none", "--allow-disabled-physics"]


def _fv3_duo_cfg(extra):
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(_FV3_DUO_ARGV + extra), parser)
    return build_config_from_args(args)


def test_fv3_duo_windows_flags_round_trip_and_validate():
    """--fv3-duo-windows KT + --fv3-duo-window-pad PAD reach DycoreConfig
    and pass validate_strict together; the defaults are None (face
    layout), so an unset pair changes nothing."""
    cfg = _fv3_duo_cfg([])
    assert cfg.dycore.fv3_duo_windows is None
    assert cfg.dycore.fv3_duo_window_pad is None
    cfg.validate_strict()
    cfg = _fv3_duo_cfg(["--fv3-duo-windows", "2", "--fv3-duo-window-pad", "5"])
    assert cfg.dycore.fv3_duo_windows == 2
    assert cfg.dycore.fv3_duo_window_pad == 5
    cfg.validate_strict()


def test_w_limiter_heat_return_cli_and_production():
    assert _fv3_duo_cfg([]).dycore.w_limiter_heat_return is True
    assert _fv3_duo_cfg(["--no-w-limiter-heat-return"]).dycore.w_limiter_heat_return is False
    assert _fv3_duo_cfg(["--w-limiter-heat-return"]).dycore.w_limiter_heat_return is True
    for name in ("amip_production_fv3duo_c24.yaml", "amip_production_fv3duo_c48.yaml"):
        fields = _resolved_deck_fields(_repo_root()/"config"/"amip"/name)
        assert fields["dycore.w_limiter_heat_return"] is True


def test_fv3_duo_fill_flag_round_trips_and_validates():
    """--fv3-duo-fill reaches DycoreConfig (default False = the oracle
    deck) and validate_strict refuses it off the fv3_duo discretization."""
    cfg = _fv3_duo_cfg([])
    assert cfg.dycore.fv3_duo_fill is False
    cfg = _fv3_duo_cfg(["--fv3-duo-fill"])
    assert cfg.dycore.fv3_duo_fill is True
    cfg.validate_strict()
    cfg = cfg._replace(dycore=cfg.dycore._replace(discretization="cdgrid"))
    with pytest.raises(ValueError, match="fv3_duo_fill"):
        cfg.validate_strict()


def test_fv3_duo_column_lane_flag_round_trips_and_validates():
    """--fv3-duo-column-lane reaches DycoreConfig (default False) and
    validate_strict accepts it with the window layout (M7: the column
    lane runs on the closed lane's layouts)."""
    cfg = _fv3_duo_cfg([])
    assert cfg.dycore.column_lane is False
    cfg = _fv3_duo_cfg(["--fv3-duo-column-lane"])
    assert cfg.dycore.column_lane is True
    cfg.validate_strict()
    cfg = _fv3_duo_cfg(["--fv3-duo-column-lane", "--fv3-duo-windows", "2",
                        "--fv3-duo-window-pad", "5"])
    cfg.validate_strict()
    assert cfg.dycore.fv3_duo_windows == 2
    cfg = _fv3_duo_cfg(["--fv3-duo-column-lane"])
    cfg = cfg._replace(dycore=cfg.dycore._replace(discretization="cdgrid"))
    with pytest.raises(ValueError, match="no column adapter"):
        cfg.validate_strict()


def test_renamed_config_keys_stay_aliases():
    """Old key spellings (RENAMED_CONFIG_KEYS) load from a stored config and
    match an old run manifest; old and new set differently is refused."""
    import hashlib
    import json
    from legoesm.driver.config import (
        RENAMED_CONFIG_KEYS, experiment_config_from_dict, migrate_renamed_keys)
    from legoesm.driver.restart import _serialize_config, config_hash_matches
    cfg = _fv3_duo_cfg(["--column-lane"])
    new = _serialize_config(cfg, "atmosphere")
    old = json.loads(json.dumps(new))
    for o, n in RENAMED_CONFIG_KEYS.items():
        for blk in (old, old["dycore"]):
            if n in blk:
                blk[o] = blk.pop(n)
    assert old != new
    assert experiment_config_from_dict(old, strict=True) == cfg
    h = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    assert config_hash_matches(h, old, cfg)
    assert not config_hash_matches(h, old, cfg._replace(
        dycore=cfg.dycore._replace(column_lane=False)))
    with pytest.raises(ValueError, match="different values"):
        migrate_renamed_keys({"fv3_duo_column_lane": True,
                              "column_lane": False})
    # a manifest spelling one key BOTH ways (codex P2 r1 #4)
    both = json.loads(json.dumps(new))
    both["dycore"]["fv3_duo_column_lane"] = both["dycore"]["column_lane"]
    hb = hashlib.sha256(json.dumps(both, sort_keys=True).encode()).hexdigest()
    assert config_hash_matches(hb, both, cfg)


def test_two_spellings_of_one_renamed_flag_are_refused():
    """--land-beta and --mpas-land-beta are one option: both on one command
    line is an error, not last-wins (codex P2 r1 #2)."""
    p = build_arg_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["--land-beta", "0.6", "--mpas-land-beta", "0.8"])
    with pytest.raises(SystemExit):
        p.parse_args(["--land-beta-soil", "--no-mpas-land-beta-soil"])
    with pytest.raises(SystemExit):
        p.parse_args(["--column-lane", "--fv3-duo-column-lane"])
    assert p.parse_args(["--mpas-land-beta", "0.8"]).land_beta == 0.8
    assert p.parse_args(["--mpas-land-beta-soil"]).land_beta_soil is True
    assert p.parse_args(["--land-beta-soil", "--no-land-beta-soil"]).land_beta_soil is False
    assert p.parse_args(["--no-land-beta-soil", "--land-beta-soil"]).land_beta_soil is True
    assert p.parse_args(["--no-land-params-refresh"]).land_params_refresh is False
    assert p.parse_args(["--fv3-duo-column-lane"]).column_lane is True
    assert p.parse_args([]).column_lane is False
    assert p.parse_args(["--land-beta", "0.6", "--land-beta", "0.7"]).land_beta == 0.7


def test_prejax_yaml_read_migrates_old_keys_without_importing_jax(tmp_path):
    """run_amip reads --config before the JAX federation decision: the alias
    migration must not pull in JAX (codex P2 r1)."""
    import subprocess
    import sys
    deck = tmp_path / "d.yaml"
    deck.write_text("fv3_duo_column_lane: true\n")
    # the loading run_amip._read_run_yaml_prejax does
    code = ("import sys, importlib.util as u; from pathlib import Path; "
            "loc = u.find_spec('legoesm.driver').submodule_search_locations[0]; "
            "s = u.spec_from_file_location('m', Path(loc) / 'run_config_yaml.py'); "
            "m = u.module_from_spec(s); "
            "s.loader.exec_module(m); "
            f"print(m.read_yaml_with_includes({str(deck)!r}), 'jax' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert out == "{'column_lane': True} False"


def test_fv3_duo_windows_without_pad_is_refused():
    """The pad is a measured per-deck halo width, never defaulted."""
    cfg = _fv3_duo_cfg(["--fv3-duo-windows", "2"])
    with pytest.raises(ValueError, match="fv3_duo_window_pad is REQUIRED"):
        cfg.validate_strict()


def test_fv3_duo_window_pad_without_windows_is_refused():
    cfg = _fv3_duo_cfg(["--fv3-duo-window-pad", "5"])
    with pytest.raises(ValueError, match="without dycore.fv3_duo_windows"):
        cfg.validate_strict()


def test_fv3_duo_windows_below_two_is_refused():
    cfg = _fv3_duo_cfg(["--fv3-duo-windows", "1", "--fv3-duo-window-pad", "5"])
    with pytest.raises(ValueError, match="int >= 2"):
        cfg.validate_strict()


def test_fv3_duo_windows_on_another_discretization_is_refused():
    parser = build_arg_parser()
    argv = [a if a != "fv3_duo" else "cdgrid" for a in _FV3_DUO_ARGV]
    args = _postprocess_args(parser.parse_args(
        argv + ["--fv3-duo-windows", "2", "--fv3-duo-window-pad", "5"]),
        parser)
    cfg = build_config_from_args(args)
    with pytest.raises(ValueError, match="only meaningful with"):
        cfg.validate_strict()


def test_cloud_cover_condensate_q_ref_round_trip_and_bounds():
    """--cloud-cover-condensate-q-ref threads into ExperimentConfig (None by
    default = scheme default, off); out-of-range refused by validate_strict."""
    parser = build_arg_parser()
    base = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert base.cloud_cover_condensate_q_ref is None
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--cloud-cover-condensate-q-ref", "3e-5"]),
        parser))
    assert cfg.cloud_cover_condensate_q_ref == 3.0e-5
    bad = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--cloud-cover-condensate-q-ref", "0.5"]),
        parser))
    with pytest.raises(Exception, match="cloud_cover_condensate_q_ref"):
        bad.validate_strict()


def test_convective_rain_to_surface_round_trips():
    """--convective-rain-to-surface reaches ExperimentConfig AND the
    ConvectionConfig the combined-physics lanes build from it."""
    from legoesm.driver.physics_pipeline import convection_config_for

    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical", "--convection", "bechtold"]),
        parser))
    assert cfg_default.convective_rain_to_surface is True      # default since 2026-09-16
    assert convection_config_for(cfg_default).rain_to_surface is True

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--no-convective-rain-to-surface",
    ]), parser))
    assert cfg.convective_rain_to_surface is False
    assert convection_config_for(cfg).rain_to_surface is False


def test_surface_height_and_saline_flags_round_trip():
    """--surface-z-ref-model-level / --surface-ocean-q-sfc-saline reach
    ExperimentConfig AND the surface sub-config turbulence_config_for builds."""
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    default_cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical", "--turbulence", "louis"]), parser))
    # CLI defaults are None = the scheme's own value: the real level height
    # is True at SurfaceLayerConfig (the production default, one place); the
    # sea-water humidity resolves to on where the lane can honour it.
    assert default_cfg.surface_z_ref_model_level is None
    assert default_cfg.surface_ocean_q_sfc_saline is None
    from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
    assert SurfaceLayerConfig().z_ref_model_level is True
    assert turbulence_config_for(default_cfg).louis.surface.z_ref_model_level is True

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "louis",
        "--surface-bulk-scheme", "coare3",
        "--surface-z-ref-model-level", "--surface-ocean-q-sfc-saline",
    ]), parser))
    assert cfg.surface_z_ref_model_level is True
    assert cfg.surface_ocean_q_sfc_saline is True
    cfg = cfg._replace(grid=cfg.grid._replace(grid_type="mpas"))
    surf = turbulence_config_for(cfg).louis.surface
    assert surf.z_ref_model_level is True
    assert surf.ocean_q_sfc_saline is True
    assert surf.bulk_scheme == "coare3"
    # a lane with no ocean/land separation cannot honour the explicit request
    with pytest.raises(ValueError, match="separates ocean from land"):
        turbulence_config_for(cfg._replace(grid=cfg.grid._replace(grid_type="cubed_sphere")))


def test_bechtold_M_b_max_threads_and_validates():
    """bechtold_M_b_max (the cloud-base mass-flux cap) threads into the
    hot-loop BechtoldConfig on BOTH resolvers and through the --params map;
    the default reproduces the production value (0.02, the value the old
    getattr fallback imposed because the field did not exist); validate_strict
    enforces the scheme's declared range (0.02, 0.15).  Before this wiring
    the cap could not be set from any MIP driver: the pipeline read a field
    named ``bechtold_m_b_max`` that no config carried."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import (
        _resolve_convection,
        convection_config_for,
    )
    from legoesm.driver.run_config_yaml import _ATM_SCALAR_PARAM_MAP

    cfg = ExperimentConfig(convection="bechtold", bechtold_M_b_max=0.08)
    assert _resolve_convection(cfg)[1].M_b_max == 0.08
    assert convection_config_for(cfg).bechtold.M_b_max == 0.08
    assert _resolve_convection(ExperimentConfig(convection="bechtold"))[1].M_b_max == 0.05   # default since 2026-09-16
    assert _ATM_SCALAR_PARAM_MAP["atm.conv.BechtoldConfig.M_b_max"] == "bechtold_M_b_max"
    with pytest.raises(ValueError, match="bechtold_M_b_max"):
        ExperimentConfig(bechtold_M_b_max=0.5).validate_strict()


def test_bechtold_enable_cmt_round_trips_and_default_is_one_value_on_every_lane():
    """--bechtold-enable-cmt reaches the BechtoldConfig leaf on both resolvers.
    The None default is the scheme's own (ON) on EVERY lane (review 2026-10-10
    F22: it used to resolve OFF on MPAS only, so one deck ran different
    physics per grid)."""
    from legoesm.driver.physics_pipeline import _resolve_convection, convection_config_for

    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold", "--bechtold-enable-cmt"]), parser))
    assert cfg.bechtold_enable_cmt is True
    assert _resolve_convection(cfg)[1].enable_cmt is True
    assert convection_config_for(cfg).bechtold.enable_cmt is True
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold", "--no-bechtold-enable-cmt"]), parser))
    assert convection_config_for(off).bechtold.enable_cmt is False
    dflt = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert dflt.bechtold_enable_cmt is None
    for gt in ("mpas", "gaussian", "cubed_sphere"):
        assert convection_config_for(dflt._replace(
            grid=dflt.grid._replace(grid_type=gt))).bechtold.enable_cmt is True


def test_emanuel_enable_cmt_round_trips():
    """--emanuel-enable-cmt reaches the EmanuelConfig leaf on both resolvers
    (#2266); unset keeps the scheme default; explicit True on a compiled
    PhysicsPipeline lane (which drops du_dt_conv) is refused."""
    from legoesm.atmosphere.physics.convection.config import EmanuelConfig
    from legoesm.driver.physics_pipeline import _resolve_convection, convection_config_for

    parser = build_arg_parser()

    def cfg_of(*extra):
        return build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--convection", "emanuel", *extra]), parser))

    on = cfg_of("--emanuel-enable-cmt")
    assert on.emanuel_enable_cmt is True
    assert _resolve_convection(on)[1].enable_cmt is True
    assert convection_config_for(on).emanuel.enable_cmt is True
    off = cfg_of("--no-emanuel-enable-cmt")
    assert convection_config_for(off).emanuel.enable_cmt is False
    dflt = cfg_of()
    assert dflt.emanuel_enable_cmt is None
    assert convection_config_for(dflt).emanuel.enable_cmt is EmanuelConfig().enable_cmt
    mpas = on._replace(grid=on.grid._replace(grid_type="mpas"))
    assert convection_config_for(mpas).mpas_cmt is True


def test_persistent_dgrid_flag_flows_to_config_1028():
    """--persistent-dgrid reaches DycoreConfig, and OFF is the default.

    #1028: carrying the cube's winds in FV3 D staggering between steps (rather
    than projecting to the corners and back every step) moved a 200-day C36
    Held-Suarez jet from 13.0 to 38.6 m/s.  The knob is only useful if a run
    script can select it, and only safe if the default leaves every existing
    run byte-identical -- both are asserted here.
    """
    parser = build_arg_parser()
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
    ]), parser))
    assert off.dycore.persistent_dgrid is False

    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--persistent-dgrid",
    ]), parser))
    assert on.dycore.persistent_dgrid is True

    # A YAML that turns it on can still be overridden back off from the CLI.
    parser2 = build_arg_parser()
    parser2.set_defaults(persistent_dgrid=True)
    back_off = build_config_from_args(_postprocess_args(parser2.parse_args([
        "--dataset", "analytical", "--no-persistent-dgrid",
    ]), parser2))
    assert back_off.dycore.persistent_dgrid is False


def test_clubb_trop_cloud_top_press_reaches_the_turbulence_kernel():
    """The CLUBB upper domain limit (CAM trop_cloud_top_press) was a scheme
    field no run could set; the flag threads it through the same single source
    the prognostic flag uses, and None keeps the scheme's own default, CAM6's
    namelist 100 Pa (namelist_defaults_cam.xml:1295)."""
    from legoesm.atmosphere.physics.turbulence.integration import (
        resolved_clubb_config,
    )
    from legoesm.driver.physics_pipeline import turbulence_config_for
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "clubb"]), parser))
    assert cfg_off.clubb_trop_cloud_top_press is None
    tc_off = turbulence_config_for(cfg_off)
    assert resolved_clubb_config(tc_off).trop_cloud_top_press == 100.0
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "clubb",
         "--clubb-trop-cloud-top-press", "15000"]), parser))
    assert turbulence_config_for(cfg_on).clubb.trop_cloud_top_press == 15000.0
    cfg_bad = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "louis",
         "--clubb-trop-cloud-top-press", "15000"]), parser))
    with pytest.raises(ValueError, match="requires turbulence='clubb'"):
        turbulence_config_for(cfg_bad)


def test_clubb_q_flux_scale_reaches_the_turbulence_kernel():
    """The cloud-base mixing probe threads through the same single source as
    the CLUBB top-press knob; None keeps the scheme's own 1.0 and the band
    lands on the kernel config.  The --params class router does NOT reach
    CLUBBConfig on the MPAS lane (the run refused with 'route into the built
    pipeline's config attributes'), which is why this is a driver field."""
    from legoesm.driver.physics_pipeline import turbulence_config_for
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "clubb"]), parser))
    assert cfg_off.clubb_q_flux_scale is None
    from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
    tc_off = materialize_sub_config(turbulence_config_for(cfg_off)).clubb
    assert (tc_off.q_flux_scale, tc_off.q_flux_scale_sigma_lo,
            tc_off.q_flux_scale_sigma_hi) == (1.0, 0.0, 1.0)
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "clubb",
         "--clubb-q-flux-scale", "2.5",
         "--clubb-q-flux-scale-sigma-band", "0.8", "0.95"]), parser))
    tc_on = turbulence_config_for(cfg_on).clubb
    assert (tc_on.q_flux_scale, tc_on.q_flux_scale_sigma_lo,
            tc_on.q_flux_scale_sigma_hi) == (2.5, 0.8, 0.95)
    cfg_bad = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "louis",
         "--clubb-q-flux-scale", "2.5",
         "--clubb-q-flux-scale-sigma-band", "0.8", "0.95"]), parser))
    with pytest.raises(ValueError, match="requires turbulence='clubb'"):
        turbulence_config_for(cfg_bad)
    # The pipeline refuses on its own (validate_strict may not have run):
    # prognostic closure, a missing band, and an override that does not carry it.
    with pytest.raises(ValueError, match="clubb_prognostic=True does not read it"):
        turbulence_config_for(cfg_on._replace(clubb_prognostic=True))
    with pytest.raises(ValueError, match="requires clubb_q_flux_scale_sigma_band"):
        turbulence_config_for(cfg_on._replace(clubb_q_flux_scale_sigma_band=None))
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    with pytest.raises(ValueError, match="turbulence_override"):
        turbulence_config_for(cfg_on._replace(
            turbulence_override=TurbulenceConfig(scheme="clubb")))
    # ... even when the override carries the same scale (its band may differ).
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    with pytest.raises(ValueError, match="turbulence_override"):
        turbulence_config_for(cfg_on._replace(turbulence_override=TurbulenceConfig(
            scheme="clubb", clubb=CLUBBConfig(q_flux_scale=2.5))))
    # The MPAS lane (model_driver) builds its turbulence config through this
    # same turbulence_config_for, so the analytical-lane assertion covers it.


def test_clubb_q_flux_scale_validate_strict_refuses_bad_band_scheme_and_prognostic():
    """validate_strict refuses the probe without a band, a reversed band, the
    prognostic closure, a band with no scale, an out-of-bounds scale and a
    non-CLUBB scheme; the well-formed pair passes."""
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    parser = build_arg_parser()
    base = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "clubb"]), parser))
    base._replace(clubb_q_flux_scale=2.5,
                  clubb_q_flux_scale_sigma_band=(0.8, 0.95)).validate_strict()
    # A YAML-style list band is accepted by validate_strict (normalised by value).
    base._replace(clubb_q_flux_scale=2.5,
                  clubb_q_flux_scale_sigma_band=[0.8, 0.95]).validate_strict()
    for kw, msg in (
        (dict(clubb_q_flux_scale=2.5), "needs clubb_q_flux_scale_sigma_band"),
        (dict(clubb_q_flux_scale=2.5, clubb_q_flux_scale_sigma_band=(0.9, 0.8)),
         "0 <= lo < hi <= 1"),
        (dict(clubb_q_flux_scale=2.5, clubb_q_flux_scale_sigma_band=(0.8, 0.95),
              clubb_prognostic=True), "prognostic closure does not read it"),
        (dict(clubb_q_flux_scale_sigma_band=(0.8, 0.95)), "does nothing on its own"),
        (dict(clubb_q_flux_scale=50.0, clubb_q_flux_scale_sigma_band=(0.8, 0.95)),
         r"clubb_q_flux_scale=50"),
        (dict(clubb_q_flux_scale=float("nan"), clubb_q_flux_scale_sigma_band=(0.8, 0.95)),
         r"clubb_q_flux_scale=nan"),
        (dict(clubb_q_flux_scale=2.5, clubb_q_flux_scale_sigma_band=(0.8, 0.9, 0.95)),
         "0 <= lo < hi <= 1"),
        (dict(clubb_q_flux_scale=2.5, clubb_q_flux_scale_sigma_band=(0.8, 0.95),
              turbulence_override=TurbulenceConfig(scheme="clubb")),
         "refused with a turbulence_override"),
        (dict(turbulence="louis", clubb_q_flux_scale=2.5,
              clubb_q_flux_scale_sigma_band=(0.8, 0.95)), "is a CLUBB field"),
    ):
        with pytest.raises(ValueError, match=msg):
            base._replace(**kw).validate_strict()


def test_clubb_trop_cloud_top_press_validate_strict_bounds_and_scheme():
    """validate_strict refuses the taper under a non-CLUBB scheme (which the
    pipeline's late check cannot see behind a turbulence_override or the
    FV 'none' early return) and refuses non-physical pressures."""
    parser = build_arg_parser()
    base = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--turbulence", "clubb"]), parser))
    base._replace(clubb_trop_cloud_top_press=15000.0).validate_strict()
    for bad in (-1.0, float("nan"), float("inf"), 1.0e9):
        with pytest.raises(ValueError, match="clubb_trop_cloud_top_press"):
            base._replace(clubb_trop_cloud_top_press=bad).validate_strict()
    with pytest.raises(ValueError, match="CLUBB field"):
        base._replace(turbulence="louis",
                      clubb_trop_cloud_top_press=15000.0).validate_strict()


def test_clubb_liquid_partition_flag_reaches_the_turbulence_kernel():
    """--clubb-liquid-partition must round-trip AND reach the nested config.

    Same two halves as the prognostic flag: a lever that lands on
    ``ExperimentConfig`` but never on the CLUBB sub-config would report success
    while the closure kept throwing its liquid away.
    """
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )

    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.clubb_liquid_partition is False

    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--turbulence", "clubb",
        "--clubb-prognostic",
        "--clubb-liquid-partition",
    ]), parser))
    assert cfg_on.clubb_liquid_partition is True
    assert turbulence_config_for(cfg_on).liquid_partition is True

    # ... and the default really is the other value on the same lane, so the
    # assertion above cannot pass by the sub-config defaulting True.
    cfg_plain = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "clubb",
        "--clubb-prognostic",
    ]), parser))
    plain_tc = materialize_sub_config(turbulence_config_for(cfg_plain))
    assert plain_tc.liquid_partition is False


def test_clubb_liquid_partition_requires_clubb_and_the_prognostic_path():
    """The exchanged liquid is the POST-ADVANCE PDF's rcm.

    Only CLUBB diagnoses one, and only the prognostic path advances the moments
    it is computed from, so both are hard requirements rather than hints.
    """
    import pytest
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    wrong_closure = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "louis",
        "--clubb-liquid-partition",
    ]), parser))
    with pytest.raises(ValueError, match="requires turbulence='clubb'"):
        turbulence_config_for(wrong_closure)

    diagnostic = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "clubb",
        "--clubb-liquid-partition",
    ]), parser))
    with pytest.raises(ValueError, match="requires clubb_prognostic=True"):
        turbulence_config_for(diagnostic)


def test_clubb_host_omega_flag_reaches_the_turbulence_kernel():
    """--clubb-host-omega round-trips, reaches TurbulenceConfig.host_omega, and
    needs CLUBB on the prognostic path; default off."""
    import pytest
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )

    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--turbulence", "clubb",
            "--clubb-prognostic"]
    cfg_plain = build_config_from_args(_postprocess_args(
        parser.parse_args(base), parser))
    assert cfg_plain.clubb_host_omega is False
    assert materialize_sub_config(
        turbulence_config_for(cfg_plain)).host_omega is False
    cfg_on = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--clubb-host-omega"]), parser))
    assert cfg_on.clubb_host_omega is True
    assert turbulence_config_for(cfg_on).host_omega is True

    wrong = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "louis",
        "--clubb-host-omega"]), parser))
    with pytest.raises(ValueError, match="requires turbulence='clubb'"):
        turbulence_config_for(wrong)
    diag = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "clubb",
        "--clubb-host-omega"]), parser))
    with pytest.raises(ValueError, match="requires clubb_prognostic=True"):
        turbulence_config_for(diag)


def test_fv3_duo_kessler_reaches_the_config_and_the_wall():
    """``--microphysics kessler`` on the duo argv reaches the config and
    passes the lane's default-deny wall (Kessler alone is the one routed
    scheme); a second active scheme next to it is still refused."""
    from legoesm.driver.component_factory import _refuse_fv3_duo_non_default
    cfg = _fv3_duo_cfg(["--microphysics", "kessler"])
    assert cfg.microphysics == "kessler"
    cfg.validate_strict()
    _refuse_fv3_duo_non_default(cfg)
    cfg = _fv3_duo_cfg(["--microphysics", "kessler", "--turbulence", "louis",
                       "--no-energy-fixer"])   # closed lane: opt out (F15)
    _refuse_fv3_duo_non_default(cfg)          # the wall allows the field...
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.vertical import create_sigma_coordinate
    with pytest.raises(ValueError, match="silently inert"):   # ...the guard does not
        create_atmosphere_dycore(cfg, create_cubed_sphere(12),
                                 create_sigma_coordinate(5))


def test_fv3_duo_div_damp_flags_round_trip_and_validate():
    """--fv3-duo-nord / --fv3-duo-d4-bg reach DycoreConfig (defaults = the
    PRODUCTION values nord=1, d4_bg=0.05, user decision 1b 2026-10-02);
    validate_strict refuses an order outside 0..3, a negative coefficient,
    and a non-default value off the fv3_duo discretization (decision B2)."""
    cfg = _fv3_duo_cfg([])
    assert (cfg.dycore.fv3_duo_nord, cfg.dycore.fv3_duo_d4_bg) == (1, 0.05)
    assert (_fv3_duo_cfg(["--fv3-duo-nord", "2", "--fv3-duo-d4-bg", "0.12"])
            .dycore.fv3_duo_nord) == 2
    cfg = _fv3_duo_cfg(["--fv3-duo-nord", "1", "--fv3-duo-d4-bg", "0.07"])
    assert (cfg.dycore.fv3_duo_nord, cfg.dycore.fv3_duo_d4_bg) == (1, 0.07)
    cfg.validate_strict()
    with pytest.raises(ValueError, match="fv3_duo_nord"):
        cfg._replace(dycore=cfg.dycore._replace(fv3_duo_nord=4)).validate_strict()
    with pytest.raises(ValueError, match="fv3_duo_d4_bg"):
        cfg._replace(dycore=cfg.dycore._replace(fv3_duo_d4_bg=-0.1)).validate_strict()
    with pytest.raises(ValueError, match="fv3_duo_nord/fv3_duo_d4_bg"):
        cfg._replace(dycore=cfg.dycore._replace(discretization="cdgrid")).validate_strict()
    _fv3_duo_cfg([]).validate_strict()


def test_fv3_duo_vtdm4_flag_round_trip_and_validate():
    """--fv3-duo-vtdm4 (user decision 2026-11-27): default None = the FV3
    rule d4_bg/3 resolved by the duo deck; an explicit value (the oracle
    deck's 0.12) reaches DycoreConfig; negative / off-lane is refused."""
    assert _fv3_duo_cfg([]).dycore.fv3_duo_vtdm4 is None
    cfg = _fv3_duo_cfg(["--fv3-duo-vtdm4", "0.12"])
    assert cfg.dycore.fv3_duo_vtdm4 == 0.12
    cfg.validate_strict()
    with pytest.raises(ValueError, match="fv3_duo_vtdm4"):
        cfg._replace(dycore=cfg.dycore._replace(fv3_duo_vtdm4=-0.1)).validate_strict()
    with pytest.raises(ValueError, match="fv3_duo_vtdm4"):
        cfg._replace(dycore=cfg.dycore._replace(discretization="cdgrid")).validate_strict()


def test_fv3_duo_sponge_flags_round_trip_and_validate():
    """--fv3-duo-sponge-{layers,factor,d2-top} reach DycoreConfig (defaults
    = production: 2 layers, factor 8, the measured coefficient; decision
    B1); validate_strict refuses a negative depth, a factor < 1, a
    negative/non-finite coefficient, and a non-default sponge off the
    fv3_duo discretization."""
    from legoesm.driver.config import DycoreConfig
    cfg = _fv3_duo_cfg([])
    d = cfg.dycore
    assert (d.fv3_duo_sponge_layers, d.fv3_duo_sponge_factor) == (2, 8.0)
    assert d.fv3_duo_sponge_d2_top == DycoreConfig().fv3_duo_sponge_d2_top > 0.0
    cfg = _fv3_duo_cfg(["--fv3-duo-sponge-layers", "0", "--fv3-duo-sponge-factor",
                        "4", "--fv3-duo-sponge-d2-top", "0.01"])
    d = cfg.dycore
    assert (d.fv3_duo_sponge_layers, d.fv3_duo_sponge_factor,
            d.fv3_duo_sponge_d2_top) == (0, 4.0, 0.01)
    cfg.validate_strict()
    for field, bad in (("fv3_duo_sponge_layers", -1), ("fv3_duo_sponge_factor", 0.5),
                       ("fv3_duo_sponge_d2_top", -0.1),
                       ("fv3_duo_sponge_d2_top", float("nan"))):
        with pytest.raises(ValueError, match=field):
            cfg._replace(dycore=cfg.dycore._replace(**{field: bad})).validate_strict()
    with pytest.raises(ValueError, match="fv3_duo_sponge_"):
        cfg._replace(dycore=cfg.dycore._replace(discretization="cdgrid")).validate_strict()


def test_cam6_duo_deck_passes_the_lane_guards_on_the_column_lane_only():
    """The CAM6 duo deck (config/amip/amip_production_fv3duo_c24.yaml) sets the
    eight physics-loop knobs validate_strict keys on the lane (cadence, CLUBB
    cloud scheme, land cadence / calibrated land, mpas_land_* / ice skin).
    The COLUMN lane runs the MPAS loop itself (model_driver._run_column_lane
    -> _run_column), so the deck must pass; the same deck on the CLOSED duo lane
    (column_lane=False) must be refused with those messages -- the
    guards are not vacuous."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_fv3duo_c24.yaml"
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc"]), parser))
    assert cfg.dycore.discretization == "fv3_duo" and cfg.dycore.column_lane
    assert cfg.column_loop_lane
    cfg.validate_strict()
    closed = cfg._replace(dycore=cfg.dycore._replace(column_lane=False))
    assert not closed.column_loop_lane
    with pytest.raises(ValueError) as ei:
        closed.validate_strict()
    msg = str(ei.value)
    for needle in ("physics_update_steps", "cld_macmic_num_steps", "cam6_clubb",
                   "land_update_seconds", "land_calibrated_physics",
                   "land_beta", "land_beta_soil", "ice_skin_prognostic"):
        assert needle in msg, needle


# The ONLY resolved-config fields the FV3 duo C24 deck may hold differently from
# the MPAS production deck (review 2026-10-10 F32: six physics rows had drifted
# under a "byte-identical" header).  Every other row is physics/land/forcing and
# must resolve to the MPAS value.
_DUO_DECK_OWN_ROWS = frozenset({
    # grid and dycore (deck ledger A, B1-B5): the MPAS-only dycore rows are
    # switched off because the duo's own sponge / damping replace them
    "grid.grid_type", "grid.resolution",
    "dycore.discretization", "dycore.dt", "dycore.column_lane",
    "dycore.vertical_form",  # as83 on MPAS and lat-lon; the duo keeps legacy
    "dycore.tracer_vertical_scheme",  # F2: FV3 uses its own operator
    "dycore.fv3_duo_sponge_layers", "dycore.fv3_duo_sponge_factor",
    "dycore.fv3_duo_sponge_d2_top", "dycore.fv3_duo_nord",
    "dycore.fv3_duo_d4_bg", "dycore.fv3_duo_fill",
    "dycore.w_limiter_heat_return",  # #2857: production explicitly selects True
    "dycore.mpas_sponge_del2_top_layers", "dycore.mpas_sponge_del2_top_factor",
    "dycore.mpas_div_damp4_scale", "dycore.mpas_vert_advection_scheme",
    "mpas_qv_smooth_del4_m4s",
    # step COUNTS at this dt; the cadence in seconds is asserted equal below
    "physics_update_steps", "rad_update_steps",
    # the same land IC recipe on this grid's own columns (a per-grid file)
    "land_ic_path",
    # subgrid orography with a two-cell resolved cutoff (user 2026-11-15)
    "subgrid_orography_path",
    # hardware, not physics: GPU g-point batch (fluxes differ by summation order)
    "rrtmgp_gpoint_batch_size",
    # RRTMGP scan vs unrolled recurrence: the MPAS deck's scan row was measured
    # on the MPAS lane only (round-off only); this deck keeps the code default
    # (user 2026-10-30)
    "rrtmgp_use_scan",
})


def _resolved_deck_fields(deck):
    """Flattened ExperimentConfig a deck resolves to through the run_amip
    --config route (dummy machine paths), keyed like amip_config_diff."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.validate.amip_config_diff import _as_plain, _flatten
    parser = build_arg_parser()
    keys = load_yaml_config(str(deck), parser)
    parser.set_defaults(**keys, _config_keys=frozenset(keys))
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc"]), parser))
    cfg.validate_strict()
    return _flatten(_as_plain(cfg))


def test_cam6_duo_deck_resolves_to_the_mpas_deck_outside_grid_intrinsic_rows():
    import yaml
    from legoesm.driver.config import migrate_renamed_keys
    amip = _repo_root() / "config" / "amip"
    # the deck file itself sets nothing but the MPAS include and its own rows
    # (closes what the resolved config cannot see: --params, machine paths);
    # an old key spelling (RENAMED_CONFIG_KEYS alias) counts as its new name
    own = migrate_renamed_keys(yaml.safe_load(
        (amip / "amip_production_fv3duo_c24.yaml").read_text()))
    assert own.get("include") == "amip_production.yaml"
    own_dests = ({k.split(".")[-1] for k in _DUO_DECK_OWN_ROWS}
                 - {"land_ic_path", "subgrid_orography_path"}
                 | {"land_ic", "subgrid_orography_file"})
    extra = set(own) - {"include"} - own_dests
    assert not extra, f"duo deck sets rows that are not its own: {sorted(extra)}"
    mpas = _resolved_deck_fields(amip / "amip_production.yaml")
    duo = _resolved_deck_fields(amip / "amip_production_fv3duo_c24.yaml")
    differ = {k for k in mpas.keys() | duo.keys()
              if repr(mpas.get(k, "<absent>")) != repr(duo.get(k, "<absent>"))}
    stray = {k: (mpas.get(k, "<absent>"), duo.get(k, "<absent>"))
             for k in sorted(differ - _DUO_DECK_OWN_ROWS)}
    assert not stray, f"duo deck differs from MPAS outside its own rows: {stray}"
    # the comparison is live: the grid itself does differ
    assert {"grid.grid_type", "dycore.discretization", "land_ic_path"} <= differ
    # physics and radiation run on the same clock (1800 s / 3600 s) on both
    for k in ("physics_update_steps", "rad_update_steps"):
        assert mpas[k] * mpas["dycore.dt"] == duo[k] * duo["dycore.dt"], k


# AMIP decks on the retired closed cube lane, refused there as a whole
# (docs/architecture/cube_duo_only_retirement.md); shrink-only.
_CLOSED_LANE_CUBE_DECKS = frozenset({
    "amip_kain_fritsch_wrf_c12.yaml", "amip_realism_c12.yaml", "amip_sota.yaml"})


def test_every_cube_deck_passes_the_cube_lanes_own_refusals():
    """``validate_strict`` does not know what the duo core cannot honour; its
    factory refuses that when a run starts.  A deck row that no longer equals
    the code default it was written for (``mpas_vert_advection_scheme``) must
    fail here and not in the queue."""
    from legoesm.driver.component_factory import (
        _create_fv3_duo_column_model, _refuse_fv3_duo_non_default)
    from legoesm.driver.run_config_yaml import load_yaml_config
    column, closed = set(), set()
    for deck in _amip_config_yamls():
        parser = build_arg_parser()
        keys = load_yaml_config(str(deck), parser)
        if keys.get("discretization") != "fv3_duo":
            continue
        parser.set_defaults(**keys, _config_keys=frozenset(keys))
        cfg = build_config_from_args(_postprocess_args(parser.parse_args(
            _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc"]),
            parser))
        if not cfg.dycore.column_lane:
            closed.add(deck.name)
            with pytest.raises(ValueError, match="fv3_duo"):
                _refuse_fv3_duo_non_default(cfg)
            continue
        column.add(deck.name)
        # without the driver's grid the factory stops after its refusals: the
        # missing grid must be the only one
        with pytest.raises(ValueError, match="cannot honour: ") as ei:
            _create_fv3_duo_column_model(cfg, cfg.grid, cfg.dycore.model_type)
        refused = str(ei.value).split("cannot honour: ", 1)[1]
        assert (refused.startswith("the driver did not build the duo grid")
                and refused.endswith("on the standard cubed sphere")), (
            f"{deck.name}: {refused}")
    assert {"amip_production_fv3duo_c24.yaml",
            "amip_production_fv3duo_c48.yaml"} <= column
    assert closed <= _CLOSED_LANE_CUBE_DECKS, closed


_DUO_C48_OWN_ROWS = frozenset({
    "grid.resolution", "dycore.dt", "physics_update_steps", "rad_update_steps",
    "land_ic_path", "subgrid_orography_path",
})


def test_duo_c48_deck_differs_from_the_c24_duo_deck_only_in_resolution_rows():
    import yaml
    from legoesm.driver.config import migrate_renamed_keys
    amip = _repo_root() / "config" / "amip"
    own = migrate_renamed_keys(yaml.safe_load(
        (amip / "amip_production_fv3duo_c48.yaml").read_text()))
    assert own.get("include") == "amip_production_fv3duo_c24.yaml"
    own_dests = ({k.split(".")[-1] for k in _DUO_C48_OWN_ROWS}
                 - {"land_ic_path", "subgrid_orography_path"}
                 | {"land_ic", "subgrid_orography_file"})
    extra = set(own) - {"include"} - own_dests
    assert not extra, f"C48 duo deck sets rows that are not its own: {sorted(extra)}"
    c24 = _resolved_deck_fields(amip / "amip_production_fv3duo_c24.yaml")
    c48 = _resolved_deck_fields(amip / "amip_production_fv3duo_c48.yaml")
    differ = {k for k in c24.keys() | c48.keys()
              if repr(c24.get(k, "<absent>")) != repr(c48.get(k, "<absent>"))}
    stray = {k: (c24.get(k, "<absent>"), c48.get(k, "<absent>"))
             for k in sorted(differ - _DUO_C48_OWN_ROWS)}
    assert not stray, f"C48 duo deck differs from C24 outside resolution rows: {stray}"
    assert {"grid.resolution", "land_ic_path"} <= differ
    assert c48["grid.resolution"] == 48
    for k in ("physics_update_steps", "rad_update_steps"):
        assert c24[k] * c24["dycore.dt"] == c48[k] * c48["dycore.dt"], k


def test_argv_distributed_mode_matches_the_parser_and_config_default():
    """The import-time federation decision reads argv by hand (before the
    driver config can be imported); it must agree with argparse on every
    spelling and with ExperimentConfig's default when the flag is absent.
    """
    from legoesm.driver.config import ExperimentConfig
    assert _ARGV_DISTRIBUTED_MODE_DEFAULT == ExperimentConfig().distributed_mode
    p = build_arg_parser()
    # the hook's accepted set IS the parser's choices (GLM)
    _mode_action = next(a for a in p._actions if a.dest == "distributed_mode")
    assert set(_mode_action.choices) == {"mpi", "spmd"}
    for argv in (["--distributed-mode", "spmd"], ["--distributed-mode=spmd"],
                 ["--days", "1", "--distributed-mode", "spmd", "--distributed"],
                 ["--distributed"], [],
                 # argparse: the LAST occurrence wins (codex)
                 ["--distributed-mode", "spmd", "--distributed-mode", "mpi"],
                 ["--distributed-mode=mpi", "--distributed-mode", "spmd"],
                 # argparse: unambiguous abbreviations are accepted (GLM)
                 ["--distributed-m", "spmd"], ["--distributed-mo=spmd"],
                 ["--distributed-", "spmd"]):
        assert _argv_distributed_mode(argv) == p.parse_args(argv).distributed_mode, argv
    # `--distributed` is the exact OTHER flag, never this option
    assert _argv_distributed_mode(["--distributed", "spmd"]) == "mpi"
    # nothing after a bare `--` is an option (argparse treats it as positional)
    assert _argv_distributed_mode(["--", "--distributed-mode", "spmd"]) == "mpi"
    # a trailing bare flag has no value: the default, same as argparse would
    # refuse -- we never federate on a half-typed flag
    assert _argv_distributed_mode(["--distributed-mode"]) == "mpi"
    # a value argparse will reject never federates (GLM)
    assert _argv_distributed_mode(["--distributed-mode", "--verbose"]) == "mpi"
    assert _argv_distributed_mode(["--distributed-mode=SPMD"]) == "mpi"


def test_argv_distributed_mode_reads_the_config_yaml(tmp_path):
    """A YAML-selected spmd deck (no flag on the command line) must federate
    too (codex): the hook reads --config through the driver's include-aware
    reader, and an explicit flag still overrides the YAML, as argparse's
    set_defaults does.
    """
    from legoesm.driver.run_config_yaml import load_yaml_config
    base = tmp_path / "base.yaml"
    base.write_text("distributed_mode: spmd\ndays: 3\n")
    deck = tmp_path / "deck.yaml"
    deck.write_text(f"include: {base.name}\ndistributed: true\n")
    p = build_arg_parser()
    assert load_yaml_config(str(deck), p)["distributed_mode"] == "spmd"
    for argv in (["--config", str(deck)], [f"--config={deck}"],
                 ["--conf", str(deck), "--days", "1"]):
        assert _argv_distributed_mode(argv) == "spmd", argv
    assert _argv_distributed_mode(["--config", str(deck),
                                   "--distributed-mode", "mpi"]) == "mpi"
    # a missing deck is main()'s error (after --help had its chance), not
    # the hook's: the default, no raise
    assert _argv_distributed_mode(["--help", "--config", str(tmp_path / "nope.yaml")]) == "mpi"
    assert _argv_distributed_mode(["--config", str(tmp_path / "nope.yaml")]) == "mpi"
    bad = tmp_path / "bad.yaml"
    bad.write_text("distributed_mode: [unclosed\n")
    assert _argv_distributed_mode(["-h", "--config", str(bad)]) == "mpi"
    assert _argv_distributed_mode(["--config", str(bad)]) == "mpi"


def test_federation_needs_spmd_mode_and_the_distributed_flag():
    """User decision 2026-10-28: the import-time hook federates only when
    SPMD mode AND --distributed are both set.  The flag reader agrees with
    argparse on every spelling; SPMD mode alone, or --distributed alone,
    does not federate.
    """
    p = build_arg_parser()
    for argv in (["--distributed"], [], ["--distributed-mode", "spmd"],
                 ["--days", "1", "--distributed", "--distributed-mode", "spmd"],
                 ["--distributed-mode=spmd", "--distributed"]):
        assert _argv_distributed_flag(argv) is p.parse_args(argv).distributed, argv
    # every prefix of --distributed is ambiguous with --distributed-mode
    for abbrev in ("--distrib", "--distribute"):
        with pytest.raises(SystemExit):
            p.parse_args([abbrev])
    assert _argv_distributed_flag(["--", "--distributed"]) is False
    assert _argv_federates(["--distributed", "--distributed-mode", "spmd"]) is True
    assert _argv_federates(["--distributed-mode", "spmd"]) is False
    assert _argv_federates(["--distributed"]) is False
    assert _argv_federates(["--distributed", "--distributed-mode", "mpi"]) is False
    assert _argv_federates(["--distributed-mode", "spmd", "--", "--distributed"]) is False


def test_deck_distributed_key_counts_as_the_flag(tmp_path):
    """User decision 2026-10-28 (codex + GLM): a deck's ``distributed: true``
    counts as --distributed, as the deck's ``distributed_mode`` key already
    counts; the hook agrees with what argparse resolves from the deck."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    on = tmp_path / "on.yaml"
    on.write_text("distributed_mode: spmd\ndistributed: true\n")
    off = tmp_path / "off.yaml"
    off.write_text("distributed_mode: spmd\ndistributed: false\n")
    mode_only = tmp_path / "mode.yaml"
    mode_only.write_text("distributed_mode: spmd\n")
    inc_base = tmp_path / "inc_base.yaml"
    inc_base.write_text("distributed: true\n")
    inc = tmp_path / "inc.yaml"   # the key arrives through an include
    inc.write_text(f"include: {inc_base.name}\ndistributed_mode: spmd\n")
    for deck, want in ((on, True), (off, False), (mode_only, False),
                       (inc, True)):
        p = build_arg_parser()
        p.set_defaults(**load_yaml_config(str(deck), p))
        argv = ["--config", str(deck)]
        assert _argv_distributed_flag(argv) is bool(p.parse_args(argv).distributed)
        assert _argv_federates(argv) is want, deck.name
    assert _argv_federates(["--config", str(mode_only), "--distributed"]) is True
    assert _argv_federates(["--config", str(on), "--distributed-mode", "mpi"]) is False
    # one deck read per decision (codex): both halves see the same file
    import scripts.run.run_amip as ra
    reads = []
    real = ra._read_run_yaml_prejax
    ra._read_run_yaml_prejax = lambda path: reads.append(path) or real(path)
    try:
        assert _argv_federates(["--config", str(on)]) is True
    finally:
        ra._read_run_yaml_prejax = real
    assert len(reads) == 1


def test_import_hook_hands_the_federation_decision_to_early_init(monkeypatch):
    """The import-time call itself passes _argv_federates: SPMD mode alone
    does not federate, SPMD mode with --distributed does."""
    import runpy
    import legoesm.parallel.early_init as ei
    seen = []
    monkeypatch.setattr(ei, "maybe_init_jax_distributed",
                        lambda **kw: seen.append(kw["federate"]))
    script = str(_repo_root() / "scripts" / "run" / "run_amip.py")
    for extra in (["--distributed-mode", "spmd"],
                  ["--distributed", "--distributed-mode", "spmd"]):
        monkeypatch.setattr(sys, "argv", [script, *extra])
        runpy.run_path(script, run_name="_federation_hook_probe")
    assert seen == [False, True]


def test_land_snow_scheme_and_emissivity_round_trip_and_decks():
    """--land-snow-scheme / --land-snow-emissivity reach ExperimentConfig, and each
    deck states its snowpack explicitly: production (and what includes it) the five
    layers of CLM5, bulk where there is no soil and in the older decks of their own."""
    from legoesm.driver.run_config_yaml import load_yaml_config, read_yaml_with_includes
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_snow_scheme == "bulk"
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--land-snow-scheme", "layered", "--land-snow-emissivity", "0.975"]),
        parser))
    assert cfg1.land_snow_scheme == "layered"
    assert cfg1.land_snow_emissivity == 0.975
    five, bulk = ("layered", "clm5"), ("bulk", "equal_mass")
    for deck, want in (("amip/amip_production", five), ("cmip/cmip_ocean_slab", five),
                       ("amip/amip_prescribed_land", bulk), ("esoteric/em2009_aquaplanet", bulk),
                       ("amip/amip_sundqvist_l36", ("bulk", None))):
        rows = read_yaml_with_includes(_repo_root() / "config" / f"{deck}.yaml")
        assert (rows["land_snow_scheme"], rows.get("land_snow_layers")) == want, deck
    for deck, want in (("amip_production", five), ("amip_sundqvist_l36", bulk)):
        p = build_arg_parser()
        p.set_defaults(**load_yaml_config(str(_repo_root() / f"config/amip/{deck}.yaml"), p))
        cfg = build_config_from_args(_postprocess_args(p.parse_args(_AMIP_DUMMY_PATHS), p))
        assert (cfg.land_snow_scheme, cfg.land_snow_layers) == want, deck


def test_land_snow_layers_round_trip_and_refusal():
    """Five equal layers by default, CLM5's with "clm5"; refused with a snowpack without
    layers and for an unknown name."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    build = lambda *flags: build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--use-multilayer-land", *flags]), parser))
    assert ExperimentConfig().land_snow_layers == build().land_snow_layers == "equal_mass"
    on = build("--land-snow-scheme", "layered", "--land-snow-layers", "clm5")
    assert on.land_snow_layers == "clm5" and "land_snow_layers" not in _errors_of(on)
    assert "land_snow_layers='clm5' requires" in _errors_of(on._replace(land_snow_scheme="bulk"))
    assert "Unknown land_snow_layers" in _errors_of(on._replace(land_snow_layers="clm4"))


@pytest.mark.parametrize("argv, match", [
    (["--land-snow-scheme", "layered"], "use_multilayer_land"),
    (["--use-multilayer-land", "--land-snow-emissivity", "0.9"], "land_snow_emissivity"),
])
def test_land_snow_options_refused_when_invalid(argv, match):
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical"] + argv), parser))
    with pytest.raises(ValueError, match=match):
        cfg.validate_strict()


@pytest.mark.parametrize("over", [
    {"convective_precip_split": "autoconversion"},
    {"convective_precip_efficiency": 0.5},
])
def test_tiedtke_refuses_surrogate_precip_knobs(over):
    """The WRF Tiedtke port closes its own precipitation; the surrogate's
    rain-split knobs would be silently inert with it (vote V14)."""
    from legoesm.driver.config import ExperimentConfig
    cfg = ExperimentConfig(convection="tiedtke", **over)
    with pytest.raises(ValueError, match="closes its own"):
        cfg.validate_strict()
    try:   # control: the same knob on Bechtold is not refused for it
        cfg._replace(convection="bechtold").validate_strict()
    except ValueError as e:
        assert "closes its own" not in str(e)


def test_corner_fill_flag_round_trip_and_production_pin(capsys):
    parser = build_arg_parser()
    default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert default.dycore.corner_fill == "avg"
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--corner-fill", "fv3_bgrid_xdir"]), parser))
    assert cfg.dycore.corner_fill == "fv3_bgrid_xdir"
    cfg.validate_strict()
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical", "--corner-fill", "fv3_bgrid"])
    assert "invalid choice" in capsys.readouterr().err
    from pathlib import Path
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = Path(__file__).resolve().parents[2] / "config/amip/amip_production.yaml"
    parser = build_arg_parser()
    keys = load_yaml_config(str(deck), parser)
    assert keys["corner_fill"] == "avg"                          # deck -> loader
    parser.set_defaults(**keys)
    cfg = build_config_from_args(parser.parse_args([]))           # loader -> config
    assert cfg.dycore.corner_fill == "avg"


def test_zm_land_fraction_flows_to_config_and_kernel():
    """--zm-land-fraction threads CLI -> ExperimentConfig -> ZhangMcFarlaneConfig;
    the default requires a land fraction; validate_strict refuses anything else."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--convection", "zhang_mcfarlane"]), parser))
    assert cfg.zm_land_fraction == "required"
    cfg_aqua = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--convection", "zhang_mcfarlane",
         "--zm-land-fraction", "none"]), parser))
    assert cfg_aqua.zm_land_fraction == "none"
    with pytest.raises(ValueError, match="zm_land_fraction"):
        cfg._replace(zm_land_fraction="bogus").validate_strict()
    from legoesm.driver.physics_pipeline import _resolve_convection
    assert _resolve_convection(cfg)[1].land_fraction == "required"
    assert _resolve_convection(cfg_aqua)[1].land_fraction == "none"
    # The legacy AMIP export keeps the policy ("none" used to come back
    # "required", so a reloaded aquaplanet config failed setup).
    from legoesm.driver.config import ExperimentConfig
    for c in (cfg, cfg_aqua):
        assert ExperimentConfig.from_amip_config(
            c.to_amip_config()).zm_land_fraction == c.zm_land_fraction


def test_production_deck_pins_the_zm_land_fraction_policy():
    from legoesm.driver.run_config_yaml import load_yaml_config
    keys = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"),
        build_arg_parser())
    assert keys["convection"] == "zhang_mcfarlane"
    assert keys["zm_land_fraction"] == "required"


def test_zm_transport_cloud_tracers_flows_to_config_and_kernel():
    """--[no-]zm-transport-cloud-tracers threads CLI -> ExperimentConfig ->
    ZhangMcFarlaneConfig and survives the AMIP export; default on (CAM6)."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--convection", "zhang_mcfarlane"]
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--no-zm-transport-cloud-tracers"]), parser))
    assert cfg_on.zm_transport_cloud_tracers is True
    assert cfg_off.zm_transport_cloud_tracers is False
    assert _resolve_convection(cfg_on)[1].transport_cloud_tracers is True
    assert _resolve_convection(cfg_off)[1].transport_cloud_tracers is False
    for c in (cfg_on, cfg_off):
        assert ExperimentConfig.from_amip_config(
            c.to_amip_config()).zm_transport_cloud_tracers == c.zm_transport_cloud_tracers
    # a quoted YAML "false" reaches the config as a str (truthy); refuse it
    with pytest.raises(ValueError, match="zm_transport_cloud_tracers"):
        cfg_on._replace(zm_transport_cloud_tracers="false").validate_strict()


def test_positivity_after_zm_flows_to_config_and_kernel():
    """--[no-]positivity-after-zm threads CLI -> ExperimentConfig ->
    ZhangMcFarlaneConfig.positivity_after_zm and survives the AMIP export."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--convection", "zhang_mcfarlane"]
    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--positivity-after-zm"]), parser))
    assert cfg_on.positivity_after_zm is True
    assert cfg_off.positivity_after_zm is False
    assert _resolve_convection(cfg_on)[1].positivity_after_zm is True
    assert _resolve_convection(cfg_off)[1].positivity_after_zm is False
    for c in (cfg_on, cfg_off):
        assert ExperimentConfig.from_amip_config(
            c.to_amip_config()).positivity_after_zm == c.positivity_after_zm
    with pytest.raises(ValueError, match="positivity_after_zm"):
        cfg_on._replace(positivity_after_zm="false").validate_strict()


def test_production_deck_pins_zm_tracer_transport_on():
    from legoesm.driver.run_config_yaml import load_yaml_config
    for deck in ("amip_production.yaml", "amip_production_fv3duo_c24.yaml"):
        keys = load_yaml_config(
            str(_repo_root() / "config" / "amip" / deck), build_arg_parser())
        assert keys["zm_transport_cloud_tracers"] is True, deck


def test_production_deck_pins_the_reference_aod():
    """User decision 2026-10-15: production's reference AOD (0.03) is a deck
    row, not the run_amip default; the duo deck inherits it via include."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    amip = _repo_root() / "config" / "amip"
    for deck in ("amip_production.yaml", "amip_production_fv3duo_c24.yaml"):
        keys = load_yaml_config(str(amip / deck), build_arg_parser())
        assert keys["aerosol_reference_aod"] == 0.03, deck
        assert _resolved_deck_fields(amip / deck)["aerosol_reference_aod"] == 0.03, deck


def test_mpas_land_params_refresh_flag_flows_to_config():
    """--mpas-land-params-refresh round-trip: default ON (user 2026-09-29),
    --no- form reaches the config, and a YAML false pin is honoured."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.land_params_refresh is True

    cfg_off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-mpas-land-params-refresh",
    ]), parser))
    assert cfg_off.land_params_refresh is False

    parser2 = build_arg_parser()
    parser2.set_defaults(land_params_refresh=False)   # simulates a YAML pin
    cfg_pin = build_config_from_args(_postprocess_args(parser2.parse_args([
        "--dataset", "analytical"]), parser2))
    assert cfg_pin.land_params_refresh is False


def test_land_canopy_snow_masking_round_trip_and_refusal():
    """Off by default; the flag reaches ExperimentConfig both ways; the
    production deck does not set it (A/B arm only, user 2026-10-03); on a lane
    where it would be inert, validation refuses it."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land",
            "--snow-albedo-feedback"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_canopy_snow_masking is False
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--land-canopy-snow-masking"]), parser))
    assert cfg1.land_canopy_snow_masking is True
    # the production deck does not set it, and with the switch on it validates
    p = build_arg_parser()
    rows = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert "land_canopy_snow_masking" not in rows
    p.set_defaults(**rows)
    prod_on = build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + ["--land-canopy-snow-masking"]), p))
    assert prod_on.land_canopy_snow_masking is True
    prod_on.validate_strict()
    bad = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--land-canopy-snow-masking"]), parser))
    with pytest.raises(ValueError, match="land_canopy_snow_masking"):
        bad.validate_strict()


def test_land_canopy_two_stream_albedo_round_trip_and_refusal():
    """Off by default and absent from the production deck; the flag reaches
    ExperimentConfig; without the masking or the refresh of the land parameters it
    would be inert and is refused."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    rows = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert "land_canopy_two_stream_albedo" not in rows
    p.set_defaults(**rows)
    prod = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    assert prod().land_canopy_two_stream_albedo is False
    on = prod("--land-canopy-snow-masking", "--land-canopy-two-stream-albedo")
    assert on.land_canopy_two_stream_albedo is True
    on.validate_strict()
    with pytest.raises(ValueError, match="land_canopy_two_stream_albedo"):
        prod("--land-canopy-two-stream-albedo").validate_strict()
    with pytest.raises(ValueError, match="land_canopy_two_stream_albedo"):
        on._replace(land_params_refresh=False).validate_strict()


def test_surface_albedo_by_band_round_trip_and_refusal():
    """Off by default and in the production deck, on in the CAM-like deck; refused
    without a surface that gives both bands or a solver that takes them."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().surface_albedo_by_band is False
    assert "surface_albedo_by_band" not in load_yaml_config(
        str(deck.with_name("amip_production.yaml")), p)
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build()
    assert on.surface_albedo_by_band is True
    assert build("--no-surface-albedo-by-band").surface_albedo_by_band is False
    refused = lambda c: "surface_albedo_by_band requires" in _errors_of(c)
    assert not refused(on)
    for kw in (dict(radiation="gray"), dict(land_canopy_two_stream_albedo=False),
               dict(sea_ice_albedo_scheme="maykut_untersteiner")):
        assert refused(on._replace(**kw)), kw


def test_land_soil_heat_scheme_round_trip_and_refusal():
    """The calibrated soil by default, CLM5's soil with its five snow layers in the
    CAM-like deck (also with snow on leaves); refused without soil layers."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_soil_heat_scheme == "calibrated"
    production = load_yaml_config(str(deck.with_name("amip_production.yaml")), p)
    assert production["land_soil_heat_scheme"] == "calibrated_organic"
    assert production["land_soil_organic_source"] == "surfdata" and ExperimentConfig().land_soil_organic_source == "clm_surfdata"
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build()
    assert on.land_soil_heat_scheme == "clm5"
    assert (on.land_snow_scheme, on.land_snow_layers, on.land_snow_insulation) == ("layered", "clm5", False)
    assert on.land_canopy_snow and on.land_canopy_implicit_ground_flux
    for scheme in ("calibrated", "calibrated_organic"):
        assert build("--land-soil-heat-scheme", scheme).land_soil_heat_scheme == scheme
    assert "land_soil_heat_scheme='calibrated_organic' requires" in _errors_of(
        on._replace(use_multilayer_land=False, land_soil_heat_scheme="calibrated_organic"))
    assert not any(k in _errors_of(on) for k in ("land_soil_heat_scheme", "land_canopy_snow ", "land_snow_"))
    assert "land_soil_heat_scheme" in _errors_of(on._replace(land_soil_heat_scheme="clm4"))
    assert "land_soil_heat_scheme='clm5' requires" in _errors_of(on._replace(use_multilayer_land=False))
    assert on.land_soil_organic_source == "clm_surfdata"
    assert build("--land-soil-organic-source", "surfdata").land_soil_organic_source == "surfdata"
    assert "land_soil_organic_source" in _errors_of(on._replace(land_soil_organic_source="surfdata"))      # clm5 reads CLM's
    assert "land_soil_organic_source" in _errors_of(on._replace(land_soil_organic_source="hwsd2"))


def test_land_plant_water_stress_round_trip_and_refusal():
    """The soil's water by default; hydraulics needs CLM5's plants, several per cell."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_plant_water_stress == "soil"
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build("--land-plant-water-stress", "hydraulics")
    assert on.land_plant_water_stress == "hydraulics" and "land_plant_water_stress" not in _errors_of(on)
    assert build("--land-plant-water-stress", "soil").land_plant_water_stress == "soil"
    assert "Unknown land_plant_water_stress" in _errors_of(on._replace(land_plant_water_stress="roots"))
    for off in (dict(land_canopy_plant_types=1), dict(land_canopy_plant_constants="calibrated"),
                dict(use_multilayer_land=False)):
        assert "land_plant_water_stress='hydraulics' requires" in _errors_of(on._replace(**off))


def test_land_snow_ground_heat_round_trip_and_refusal():
    """Shared by default; in the CAM6-like deck snow and bare soil take their own heat."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_snow_ground_heat == "shared"
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build()
    assert on.land_snow_ground_heat == "own" and "land_snow_ground_heat" not in _errors_of(on)
    assert build("--land-snow-ground-heat", "shared").land_snow_ground_heat == "shared"
    assert "Unknown land_snow_ground_heat" in _errors_of(on._replace(land_snow_ground_heat="x"))
    assert "land_snow_ground_heat='own' requires" in _errors_of(on._replace(use_multilayer_land=False))


def test_land_rain_snow_split_round_trip_and_refusal():
    """Rain and snow as the atmosphere delivers them by default; CLM5's split in the deck."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_rain_snow_split == "air"
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build()
    assert on.land_rain_snow_split == "clm5" and "land_rain_snow_split" not in _errors_of(on)
    assert build("--land-rain-snow-split", "air").land_rain_snow_split == "air"
    assert "Unknown land_rain_snow_split" in _errors_of(on._replace(land_rain_snow_split="x"))
    assert "land_rain_snow_split='clm5' requires" in _errors_of(on._replace(use_multilayer_land=False))


def test_land_soil_water_scheme_round_trip_and_refusal():
    """The reference soils by default; CLM5's soil water needs soil layers that freeze."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_soil_water_scheme == "reference"
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build("--land-soil-water-scheme", "clm5")
    assert on.land_soil_water_scheme == "clm5" and "land_soil_water_scheme" not in _errors_of(on)
    assert build("--land-soil-water-scheme", "reference").land_soil_water_scheme == "reference"
    assert "Unknown land_soil_water_scheme" in _errors_of(on._replace(land_soil_water_scheme="clm4"))
    for off in ("use_multilayer_land", "land_soil_freeze_thaw"):
        assert "land_soil_water_scheme='clm5' requires" in _errors_of(on._replace(**{off: False}))


def test_land_soil_column_round_trip_and_refusal():
    """The land set-up's layers by default; CLM5's column needs its soil water, soil heat and ground water."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_soil_column == "calibrated"
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build("--land-soil-column", "clm5")
    assert on.land_soil_column == "clm5" and "land_soil_column" not in _errors_of(on)
    assert build("--land-soil-column", "calibrated").land_soil_column == "calibrated"
    assert "Unknown land_soil_column" in _errors_of(on._replace(land_soil_column="clm4"))
    for off in (dict(land_soil_water_scheme="reference"), dict(land_soil_heat_scheme="calibrated"),
                dict(land_surface_water_scheme="pond")):
        assert "land_soil_column='clm5' requires" in _errors_of(on._replace(**off))


def test_land_ground_exchange_and_plant_types_round_trip_and_refusal():
    """This model's ground exchange, one plant type and its own constants by default, CLM5's
    with five types in the CAM-like deck; refused where nothing reads them."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    names = ("land_ground_exchange", "land_canopy_plant_types", "land_canopy_plant_constants")
    of = lambda c: tuple(getattr(c, n) for n in names)
    assert of(ExperimentConfig()) == ("sellers", 1, "calibrated")
    assert not set(names) & set(load_yaml_config(str(deck.with_name("amip_production.yaml")), p))
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build()
    assert of(on) == ("clm5", 5, "clm5")
    assert of(build("--land-ground-exchange", "sellers", "--land-canopy-plant-types", "1",
                    "--land-canopy-plant-constants", "calibrated")) == ("sellers", 1, "calibrated")
    assert not any(n in _errors_of(on) for n in names)
    for bad, name in ((dict(land_ground_exchange="clm4"), "land_ground_exchange"),
                      (dict(land_params_refresh=False), "land_ground_exchange='clm5' requires"),
                      (dict(land_surface_scheme="simple_seb"), "land_canopy_plant_constants='clm5' requires"),
                      (dict(land_canopy_plant_constants="clm4"), "land_canopy_plant_constants"),
                      (dict(land_canopy_plant_types=0), "land_canopy_plant_types must be"),
                      (dict(land_canopy_plant_types=18), "land_canopy_plant_types must be"),
                      (dict(land_canopy_two_stream_albedo=False), "land_canopy_plant_types > 1 requires")):
        assert name in _errors_of(on._replace(**bad)), bad


def test_land_light_and_snow_brightness_round_trip_and_refusal():
    """Ryu's light by default, CLM5's in the CAM-like deck; refused without the brightness
    and the plant constants it shares.  Likewise the brightness of the snow layers."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    p = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_cam6_faithful.yaml"
    assert ExperimentConfig().land_canopy_sw_scheme == "ryu"
    assert "land_canopy_sw_scheme" not in load_yaml_config(str(deck.with_name("amip_production.yaml")), p)
    p.set_defaults(**load_yaml_config(str(deck), p))
    build = lambda *flags: build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))
    on = build()
    assert on.land_canopy_sw_scheme == "clm5" and "land_canopy_sw_scheme" not in _errors_of(on)
    assert build("--land-canopy-sw-scheme", "ryu").land_canopy_sw_scheme == "ryu"
    assert "Unknown land_canopy_sw_scheme" in _errors_of(on._replace(land_canopy_sw_scheme="clm4"))
    for off in (dict(land_canopy_two_stream_albedo=False), dict(land_canopy_plant_constants="calibrated")):
        assert "land_canopy_sw_scheme='clm5' requires" in _errors_of(on._replace(**off)), off
    # the latent heats: at the surface's temperature by default, CLM5's in the CAM-like deck
    assert ExperimentConfig().land_constant_latent_heat is False and on.land_constant_latent_heat
    assert build("--no-land-constant-latent-heat").land_constant_latent_heat is False
    assert "land_constant_latent_heat" not in _errors_of(on)
    assert "land_constant_latent_heat=True requires" in _errors_of(on._replace(land_surface_scheme="simple_seb"))
    # the coupler's air: with CICE's law for the ice of the split only
    assert on.surface_coupler_air and "surface_coupler_air" not in _errors_of(on)
    assert "surface_coupler_air=True needs" in _errors_of(on._replace(sea_ice_tile_law="ice_most"))
    # the brightness of the snow layers: by age by default, CLM5's in the CAM-like deck
    assert ExperimentConfig().land_snow_albedo_scheme == "age"
    assert on.land_snow_albedo_scheme == "snicar" and "land_snow_albedo_scheme" not in _errors_of(on)
    assert build("--land-snow-albedo-scheme", "age").land_snow_albedo_scheme == "age"
    assert "Unknown land_snow_albedo_scheme" in _errors_of(on._replace(land_snow_albedo_scheme="clm4"))
    for off in (dict(land_snow_scheme="bulk"), dict(surface_albedo_by_band=False),
                dict(land_canopy_snow_masking=False), dict(land_params_refresh=False)):
        assert "land_snow_albedo_scheme='snicar' requires" in _errors_of(on._replace(**off)), off
    # water on the ground: a pond over the column by default, CLM5's in the CAM-like deck
    assert ExperimentConfig().land_surface_water_scheme == "pond"
    assert on.land_surface_water_scheme == "clm5" and "land_surface_water_scheme" not in _errors_of(on)
    assert build("--land-surface-water-scheme", "pond").land_surface_water_scheme == "pond"
    assert "Unknown land_surface_water_scheme" in _errors_of(on._replace(land_surface_water_scheme="clm4"))
    for off in (dict(land_snow_scheme="bulk"), dict(land_soil_freeze_thaw=False),
                dict(land_ground_exchange="sellers"), dict(land_params_refresh=False)):
        assert "land_surface_water_scheme='clm5' requires" in _errors_of(on._replace(**off)), off


def _errors_of(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return str(e)
    return ""


def test_land_canopy_snow_round_trip_widths_and_refusal():
    """Canopy snow (CLM5 ON_RAD): off by default and absent from the production
    deck; the switch and both widths reach ExperimentConfig and the land
    config; it is refused without the masking, and a width without the switch
    or outside the RULE 5 range is refused."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land",
            "--snow-albedo-feedback", "--land-surface-scheme", "two_leaf"]
    cfg0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert cfg0.land_canopy_snow is False
    assert cfg0.land_canopy_snow_temperature_width_K is None
    cfg1 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--land-canopy-snow-masking", "--land-canopy-snow",
                "--land-canopy-snow-temperature-width-K", "0",
                "--land-canopy-snow-relative-width", "0.02"]), parser))
    assert cfg1.land_canopy_snow is True
    assert cfg1.land_canopy_snow_temperature_width_K == 0.0
    assert cfg1.land_canopy_snow_relative_width == 0.02
    p = build_arg_parser()
    rows = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    assert "land_canopy_snow" not in rows
    p.set_defaults(**rows)

    def prod(*flags):
        return build_config_from_args(_postprocess_args(
            p.parse_args(_AMIP_DUMMY_PATHS + list(flags)), p))

    prod("--land-canopy-snow-masking", "--land-canopy-snow").validate_strict()
    with pytest.raises(ValueError, match="land_canopy_snow requires"):
        prod("--land-canopy-snow").validate_strict()
    with pytest.raises(ValueError, match="land_canopy_snow is off"):
        prod("--land-canopy-snow-relative-width", "0.02").validate_strict()
    with pytest.raises(ValueError, match="relative_width"):
        prod("--land-canopy-snow-masking", "--land-canopy-snow",
             "--land-canopy-snow-relative-width", "1e-30").validate_strict()
    with pytest.raises(ValueError, match="relative_width must be <= 1"):
        prod("--land-canopy-snow-masking", "--land-canopy-snow",
             "--land-canopy-snow-relative-width", "3").validate_strict()
    ramp = prod("--land-canopy-snow-masking", "--land-canopy-snow",
                "--land-canopy-snow-fcansno-ramp", "0")
    assert ramp.land_canopy_snow_fcansno_ramp == 0.0
    ramp.validate_strict()


def test_land_canopy_smoothing_widths_round_trip_and_validate():
    parser = build_arg_parser()
    cfg0 = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg0.land_canopy_rh_cap_smoothing_width is None
    assert cfg0.land_canopy_zeta_cap_smoothing_width is None
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--use-multilayer-land",
        "--land-surface-scheme", "two_leaf",
        "--land-canopy-rh-cap-smoothing-width", "0.02",
        "--land-canopy-zeta-cap-smoothing-width", "0.03"]), parser))
    assert cfg.land_canopy_rh_cap_smoothing_width == 0.02
    assert cfg.land_canopy_zeta_cap_smoothing_width == 0.03
    try:
        cfg.validate_strict()
    except ValueError as exc:            # unrelated deck errors are not ours
        assert "smoothing_width" not in str(exc), exc
    for bad, match in (
            (cfg._replace(land_canopy_zeta_cap_smoothing_width=0.0),
             "zeta_cap_smoothing_width"),
            (cfg._replace(land_canopy_rh_cap_smoothing_width=1.0),
             "rh_cap_smoothing_width"),
            (cfg._replace(land_surface_scheme="simple_seb"), "inert"),
            (cfg._replace(use_multilayer_land=False), "inert")):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_production_deck_names_both_canopy_smoothing_widths():
    """The resolved production config records both widths (not defaults)."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    from legoesm.land.canopy.config import CanopyConfig
    p = build_arg_parser()
    rows = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), p)
    p.set_defaults(**rows)
    cfg = build_config_from_args(_postprocess_args(
        p.parse_args(_AMIP_DUMMY_PATHS), p))
    d = CanopyConfig()
    assert cfg.land_canopy_rh_cap_smoothing_width == d.rh_cap_smoothing_width
    assert cfg.land_canopy_zeta_cap_smoothing_width == d.zeta_cap_smoothing_width
    assert cfg.land_canopy_most_n_iters == d.most_n_iters == 10
    assert cfg.land_canopy_solve_group == d.solve_group == 0
    assert cfg.land_canopy_implicit_ground_flux is d.implicit_ground_flux is True
    assert cfg.land_canopy_fallback_from_last_iterate is d.fallback_from_last_iterate is True


def test_land_canopy_solve_group_round_trip_and_validate():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--use-multilayer-land",
        "--land-surface-scheme", "two_leaf", "--land-canopy-solve-group", "64"]), parser))
    assert cfg.land_canopy_solve_group == 64
    for bad, match in ((cfg._replace(land_canopy_solve_group=-1), "solve_group"),
                       (cfg._replace(land_surface_scheme="simple_seb"), "inert")):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_land_canopy_schedule_round_trip_and_validate():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--use-multilayer-land", "--land-surface-scheme", "two_leaf",
        "--land-canopy-compact-initial-passes", "5", "--land-canopy-compact-batch-size", "1024",
        "--land-canopy-retry-steps", "40"]), parser))
    assert (cfg.land_canopy_compact_initial_passes, cfg.land_canopy_compact_batch_size,
            cfg.land_canopy_retry_steps) == (5, 1024, 40)
    for bad, match in ((cfg._replace(land_canopy_compact_initial_passes=-1), "compact_initial_passes"),
                       (cfg._replace(land_canopy_compact_batch_size=2.5), "compact_batch_size"),
                       (cfg._replace(land_canopy_compact_batch_size=None), "retry_steps needs"),
                       (cfg._replace(land_canopy_retry_steps=-1), "retry_steps"),
                       (cfg._replace(land_canopy_solve_group=64), "solve_group=0"),
                       (cfg._replace(land_surface_scheme="simple_seb"), "inert")):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_land_canopy_implicit_flux_and_fallback_round_trip_and_validate():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--use-multilayer-land",
        "--land-surface-scheme", "two_leaf", "--no-land-canopy-implicit-ground-flux",
        "--no-land-canopy-fallback-from-last-iterate"]), parser))
    assert cfg.land_canopy_implicit_ground_flux is False
    assert cfg.land_canopy_fallback_from_last_iterate is False
    for bad, match in (
            (cfg._replace(land_canopy_implicit_ground_flux=1), "implicit_ground_flux"),
            (cfg._replace(land_canopy_fallback_from_last_iterate="yes"),
             "fallback_from_last_iterate"),
            (cfg._replace(land_surface_scheme="simple_seb"), "inert")):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_land_canopy_most_n_iters_round_trip_and_validate():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--use-multilayer-land",
        "--land-surface-scheme", "two_leaf", "--land-canopy-most-n-iters", "7"]), parser))
    assert cfg.land_canopy_most_n_iters == 7
    for bad, match in ((cfg._replace(land_canopy_most_n_iters=0), "most_n_iters"),
                       (cfg._replace(land_surface_scheme="simple_seb"), "inert")):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_forcing_hold_outside_file_years_round_trips_and_defaults_off():
    """F37 (review 2026-10-10): a date outside a multi-year forcing file
    raises unless --forcing-hold-outside-file-years opts in; the flag reaches
    ExperimentConfig and the driver's ozone / aerosol forcing configs."""
    parser = build_arg_parser()
    base = ["--dataset", "analytical"]
    off = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    on = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--forcing-hold-outside-file-years"]), parser))
    assert off.forcing_hold_outside_file_years is False
    assert on.forcing_hold_outside_file_years is True


def test_mpas_vert4_flux_form_tracers_flag_flows_to_dycore_config():
    """--mpas-vert4-flux-form-tracers reaches DycoreConfig as a tuple; absent
    means the default (none since 2026-10-15: q_v takes the log form); the bare
    flag means none."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.mpas_vert4_flux_form_tracers == ()
    cfg_none = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-vert4-flux-form-tracers"]), parser))
    assert cfg_none.dycore.mpas_vert4_flux_form_tracers == ()
    # The pre-2026-10-15 spelling (flux flag alone) now overlaps the log default:
    # a hard error that names the flag to add (user decision by vote 2026-10-15).
    old = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-vert4-flux-form-tracers", "q_v"]), parser))
    with pytest.raises(ValueError, match=r"--mpas-vert4-log-form-tracers with no names"):
        old.validate_strict()
    cfg_set = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-vert4-flux-form-tracers", "q_v",
        "--mpas-vert4-log-form-tracers"]), parser))
    assert cfg_set.dycore.mpas_vert4_flux_form_tracers == ("q_v",)
    cfg_set.validate_strict()
    # a typo'd tracer name is refused at validation (the dycore would skip it)
    for typo in (("qv",), ("trc_q_v",), "q_v", ""):
        bad = cfg_set._replace(dycore=cfg_set.dycore._replace(
            mpas_vert4_flux_form_tracers=typo))
        with pytest.raises(ValueError, match="mpas_vert4_flux_form_tracers"):
            bad.validate_strict()


def test_mpas_vert4_log_form_tracers_flag_flows_to_dycore_config():
    """--mpas-vert4-log-form-tracers reaches DycoreConfig as a tuple; absent
    means q_v (code default since 2026-10-15, user decision); typos and an
    overlap with the flux-form list are refused at validation."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.dycore.mpas_vert4_log_form_tracers == ("q_v",)
    assert cfg_default.dycore.mpas_vert4_flux_form_tracers == ()
    cfg_default.validate_strict()
    from legoesm.driver.config import DycoreConfig
    assert DycoreConfig().mpas_vert4_log_form_tracers == ("q_v",)
    assert DycoreConfig().mpas_vert4_flux_form_tracers == ()
    cfg_set = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mpas-vert4-flux-form-tracers",
        "--mpas-vert4-log-form-tracers", "q_v"]), parser))
    assert cfg_set.dycore.mpas_vert4_log_form_tracers == ("q_v",)
    assert cfg_set.dycore.mpas_vert4_flux_form_tracers == ()
    cfg_set.validate_strict()
    for typo in (("qv",), "q_v", ""):
        bad = cfg_set._replace(dycore=cfg_set.dycore._replace(
            mpas_vert4_log_form_tracers=typo))
        with pytest.raises(ValueError, match="mpas_vert4_log_form_tracers"):
            bad.validate_strict()
    both = cfg_set._replace(dycore=cfg_set.dycore._replace(
        mpas_vert4_flux_form_tracers=("q_v",)))
    with pytest.raises(ValueError, match="each tracer takes one filter form"):
        both.validate_strict()


def test_production_deck_selects_log_form_vapour_filter():
    """Production deck -> loader -> DycoreConfig: vapour takes the log form of
    the MPAS vertical del4 filter and no tracer takes the flux form (user
    approved 2026-10-15).  Red if the deck row is dropped or reverted."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    keys = load_yaml_config(
        str(_repo_root() / "config" / "amip" / "amip_production.yaml"), parser)
    parser.set_defaults(**keys)
    # No _postprocess_args: it needs forcing paths the deck lacks and does not
    # touch the vert4 keys (same as the div-damp4 deck test).
    cfg = build_config_from_args(parser.parse_args([]))
    assert cfg.dycore.mpas_vert4_log_form_tracers == ("q_v",)
    assert cfg.dycore.mpas_vert4_flux_form_tracers == ()


_DRY_BASE = ["--ic", "default", "--grid-type", "latlon",
             "--dataset", "analytical", "--dry-run"]


def test_dry_run_reports_missing_input_and_returns_1(tmp_path, capsys):
    from scripts.run.run_amip import main
    gone = str(tmp_path / "no_such_restart.npz")
    assert main(_DRY_BASE + ["--restart-from", gone]) == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and gone in out
    assert "Setup..." not in out


def test_dry_run_all_present_returns_0(tmp_path, capsys):
    from scripts.run.run_amip import main
    here = tmp_path / "restart.npz"
    here.write_bytes(b"")
    assert main(_DRY_BASE + ["--restart-from", str(here)]) == 0
    out = capsys.readouterr().out
    assert "all input files present" in out and "MISSING" not in out


def test_dry_run_builtin_topography_is_not_a_file(capsys):
    from scripts.run.run_amip import main
    assert main(_DRY_BASE + ["--topography", "gaussian"]) == 0
    assert "not used  topography" in capsys.readouterr().out


def test_dry_run_reports_missing_ml_stats(tmp_path, capsys):
    from scripts.run.run_amip import main
    gone = str(tmp_path / "no_such_stats.npz")
    assert main(_DRY_BASE + ["--physics-parameterization-stats", gone]) == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and gone in out


def test_dry_run_reports_missing_aimip_checkpoint_before_loading(tmp_path, capsys):
    from scripts.run.run_amip import main
    gone = str(tmp_path / "no_such_aimip.eqx")
    assert main(_DRY_BASE + ["--aimip-classical-checkpoint", gone]) == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and gone in out


def test_dry_run_finds_suffixless_aimip_checkpoint(tmp_path, capsys):
    from scripts.run.run_amip import main
    (tmp_path / "epoch_0019.eqx").write_bytes(b"")
    assert main(_DRY_BASE + ["--aimip-classical-checkpoint",
                             str(tmp_path / "epoch_0019")]) == 0
    assert "MISSING" not in capsys.readouterr().out


def test_dry_run_suffixless_aimip_checkpoint_checks_the_eqx_file(tmp_path, capsys):
    from scripts.run.run_amip import main
    (tmp_path / "exp1").mkdir()  # the literal path exists; the loader opens exp1.eqx
    assert main(_DRY_BASE + ["--aimip-classical-checkpoint",
                             str(tmp_path / "exp1")]) == 1
    assert "MISSING" in capsys.readouterr().out
    (tmp_path / "exp1.eqx").mkdir()  # a directory is not a checkpoint file
    assert main(_DRY_BASE + ["--aimip-classical-checkpoint",
                             str(tmp_path / "exp1")]) == 1


def test_dry_run_keeps_aimip_spectral_refusal(tmp_path):
    from scripts.run.run_amip import main
    gone = str(tmp_path / "no_such_aimip.eqx")
    with pytest.raises(SystemExit, match="AIMIP-classical forces tiedtke"):
        main(["--ic", "default", "--grid-type", "gaussian",
              "--discretization", "spectral",
              "--dataset", "analytical", "--dry-run",
              "--aimip-classical-checkpoint", gone])


def test_dry_run_exit_code_reaches_the_shell(tmp_path):
    import subprocess
    gone = str(tmp_path / "no_such_restart.npz")
    proc = subprocess.run(
        [sys.executable, "scripts/run/run_amip.py", *_DRY_BASE,
         "--restart-from", gone],
        capture_output=True, text=True, env={**__import__("os").environ,
                                             "JAX_PLATFORMS": "cpu"})
    assert proc.returncode == 1, proc.stderr[-2000:]


def test_latlon48_deck_resolves_div4_and_cam_polar_cutoff_into_the_dycore():
    """The lat-lon production deck (NEW lat-lon baseline 2026-10-13) resolves
    to the MPAS deck's div-4 scale and CAM's polar-filter start, and both
    reach the dycore the run steps (resolved config + factory, not deck text)."""
    import math
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.driver.run_config_yaml import load_yaml_config
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    amip = _repo_root() / "config" / "amip"
    ll = _resolved_deck_fields(amip / "amip_production_latlon48.yaml")
    mpas = _resolved_deck_fields(amip / "amip_production.yaml")
    assert ll["dycore.mpas_div_damp4_scale"] == mpas["dycore.mpas_div_damp4_scale"] == 1.0
    assert ll["dycore.use_polar_filter"] is True
    # CAM: acos(min(0.81, 96/94)), a LATITUDE (CAM compares cos(lat) with it)
    assert ll["dycore.polar_filter_cutoff_deg"] == 35.9041
    assert abs(ll["dycore.polar_filter_cutoff_deg"] - math.degrees(math.acos(0.81))) < 1e-4
    parser = build_arg_parser()
    keys = load_yaml_config(str(amip / "amip_production_latlon48.yaml"), parser)
    parser.set_defaults(**keys, _config_keys=frozenset(keys))
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc"]), parser))
    grid = create_latlon_grid(n_lat=cfg.grid.resolution, radius=constants.R_earth,
                              omega=constants.Omega)
    dyn = create_atmosphere_dycore(cfg, grid, make_cam6_l32_levels(),
                                   latlon_native_grid=grid).dyn
    assert dyn.config.nu_div4_scale == 1.0
    assert dyn.config.use_polar_filter is True
    assert dyn.config.vertical_form == "as83"
    assert dyn.config.polar_filter_cutoff_deg == 35.9041
    assert dyn.dt == cfg.dycore.dt == 450.0
def test_mcfarlane_effgw_oro_flag_flows_to_config():
    """--mcfarlane-effgw-oro round-trips into ExperimentConfig (#1712); the
    default is CAM6's 0.125 and the production deck pins that value."""
    parser = build_arg_parser()
    cfg_default = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_default.mcfarlane_effgw_oro == 0.125

    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--mcfarlane-effgw-oro", "0.3",
    ]), parser))
    assert cfg.mcfarlane_effgw_oro == 0.3

    from pathlib import Path
    deck = str(Path(__file__).resolve().parents[2]
               / "config/amip/amip_production.yaml")
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    # The deck sets the dest as a parser default, exactly as main() applies it.
    assert load_yaml_config(deck, parser)["mcfarlane_effgw_oro"] == 0.125


def test_kain_fritsch_variant_round_trips_and_threads():
    """--kain-fritsch-variant reaches the KainFritschConfig leaf, survives the
    AMIP flat round-trip, and defaults to the smooth surrogate (PR #2249)."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import convection_config_for
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "kain_fritsch",
        "--kain-fritsch-variant", "wrf_kfeta"]), parser))
    assert on.kain_fritsch_variant == "wrf_kfeta"
    assert convection_config_for(on).kain_fritsch.variant == "wrf_kfeta"
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "kain_fritsch"]), parser))
    assert off.kain_fritsch_variant == "smooth"
    assert convection_config_for(off).kain_fritsch.variant == "smooth"
    for v in ("smooth", "wrf_kfeta"):
        cfg = ExperimentConfig(convection="kain_fritsch", kain_fritsch_variant=v)
        assert ExperimentConfig.from_amip_config(
            cfg.to_amip_config()).kain_fritsch_variant == v
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "analytical",
                           "--kain-fritsch-variant", "wrf"])


def test_kain_fritsch_variant_validate_strict():
    """Unknown variant and a surrogate-only field on the WRF variant both fail
    at load, not at the first physics call."""
    from legoesm.driver.config import ExperimentConfig
    ExperimentConfig(convection="kain_fritsch",
                     kain_fritsch_variant="wrf_kfeta").validate_strict()
    with pytest.raises(ValueError, match="kain_fritsch_variant must be one of"):
        ExperimentConfig(convection="kain_fritsch",
                         kain_fritsch_variant="wrf").validate_strict()
    with pytest.raises(ValueError, match="precip_efficiency"):
        ExperimentConfig(convection="kain_fritsch", kain_fritsch_variant="wrf_kfeta",
                         convective_precip_efficiency=0.5).validate_strict()
    # the smooth default keeps accepting the shared rain split
    ExperimentConfig(convection="kain_fritsch",
                     convective_precip_efficiency=0.5).validate_strict()


def test_amip_kain_fritsch_wrf_deck_selects_the_opt_in():
    """The committed opt-in deck (cube C12) resolves to the WRF KF-Eta variant
    and passes validate_strict, including the port's surrogate-field check."""
    from legoesm.driver.physics_pipeline import convection_config_for
    from legoesm.driver.run_config_yaml import load_yaml_config
    from legoesm.atmosphere.physics.convection.kain_fritsch_wrf import (
        check_wrf_kfeta_config,
    )
    deck = _repo_root() / "config" / "amip" / "amip_kain_fritsch_wrf_c12.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    assert cfg.convection == "kain_fritsch"
    assert cfg.kain_fritsch_variant == "wrf_kfeta"
    cc = convection_config_for(cfg)
    assert cc.kain_fritsch.variant == "wrf_kfeta"
    check_wrf_kfeta_config(cc.kain_fritsch)
    cfg.validate_strict()


_CMIP_ID_FLAGS = (
    ("cmip_drs_tree", "--cmip-drs-tree", True),
    ("cmip_institution_id", "--cmip-institution-id", "INST-X"),
    ("cmip_source_id", "--cmip-source-id", "SRC-1-0"),
    ("cmip_variant_label", "--cmip-variant-label", "r2i1p1f1"),
)


def test_cmip_writer_identity_flags_round_trip_and_keep_defaults():
    """drs_tree / institution_id / source_id / variant_label reach
    OutputConfig from the CLI; unset, they equal CFWriter's own defaults."""
    import inspect
    from legoesm.io.cmor_output import CFWriter
    parser = build_arg_parser()
    base = ["--dataset", "analytical"]
    out0 = build_config_from_args(_postprocess_args(
        parser.parse_args(base), parser)).output
    sig = inspect.signature(CFWriter).parameters
    assert out0.cmip_drs_tree is sig["drs_tree"].default is False
    assert out0.cmip_institution_id == sig["institution_id"].default
    assert out0.cmip_variant_label == sig["variant_label"].default
    assert out0.cmip_source_id == "legoESM-1-0"   # the collector's old literal
    argv = list(base)
    for _f, flag, val in _CMIP_ID_FLAGS:
        argv += [flag] if val is True else [flag, val]
    out1 = build_config_from_args(_postprocess_args(
        parser.parse_args(argv), parser)).output
    for field, _flag, val in _CMIP_ID_FLAGS:
        assert getattr(out1, field) == val, field


def test_cmip_writer_identity_keys_are_deckable(tmp_path):
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = tmp_path / "deck.yaml"
    deck.write_text("cmip_drs_tree: true\ncmip_institution_id: INST-X\n"
                    "cmip_source_id: SRC-1-0\ncmip_variant_label: r2i1p1f1\n")
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    out = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser)).output
    for field, _flag, val in _CMIP_ID_FLAGS:
        assert getattr(out, field) == val, field


def test_model_driver_threads_cmip_identity_to_the_collector(monkeypatch):
    """ModelDriver._create_diagnostics hands the OutputConfig fields to the
    DiagnosticCollector (captured before any grid work)."""
    import types
    import numpy as np
    from legoesm.driver import model_driver as md
    from legoesm.driver.config import ExperimentConfig, OutputConfig

    class _Stop(Exception):
        pass

    seen = {}

    def _capture(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(md, "DiagnosticCollector", _capture)
    out = OutputConfig(cmip_output=True, cmip_drs_tree=True,
                       cmip_institution_id="INST-X",
                       cmip_source_id="SRC-1-0",
                       cmip_variant_label="r2i1p1f1")
    sig = types.SimpleNamespace(sigma_full=np.ones(2), dsigma=np.ones(2))
    ns = types.SimpleNamespace(
        config=ExperimentConfig(output=out, cloud_scheme="none"),
        sigma=sig, _output_dir="")
    with pytest.raises(_Stop):
        md.ModelDriver._create_diagnostics(ns)
    for field, _flag, val in _CMIP_ID_FLAGS:
        assert seen[field] == val, field


def test_climateeval_ids_follow_cmip_flags_unless_given():
    from unittest.mock import MagicMock, patch
    from legoesm.driver.climateeval_hook import maybe_run_climateeval
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--cmip-source-id", "SRC-1-0",
         "--cmip-variant-label", "r2i1p1f1"]), parser))
    out = cfg.output._replace(
        evaluation=cfg.output.evaluation._replace(enabled=True))
    with patch("legoesm.driver.climateeval_hook.subprocess.run",
               return_value=MagicMock(returncode=0)) as run:
        maybe_run_climateeval(cfg._replace(output=out), "/tmp/run")
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("--model-id") + 1] == "SRC-1-0"
    assert cmd[cmd.index("--variant-id") + 1] == "r2i1p1f1"


_LY_WIDTH_FIELDS = ("surface_large_yeager_neutral_width",
                    "surface_large_yeager_dthv_width",
                    "surface_large_yeager_cd_cutoff_width")


def test_large_yeager_width_flags_default_bit_identical():
    """Unset Large-Yeager width flags (#2241) leave ExperimentConfig at its own
    defaults exactly (no new value chosen by the CLI)."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args(["--dataset", "analytical"]),
                             parser)
    cfg = build_config_from_args(args)
    for f in _LY_WIDTH_FIELDS:
        assert getattr(cfg, f) == getattr(ExperimentConfig(), f)


def test_large_yeager_width_flags_thread_to_config():
    """Each --surface-large-yeager-*-width flag reaches its ExperimentConfig
    field (0 = AeroBulk hard switch, the reference limit)."""
    parser = build_arg_parser()
    args = parser.parse_args([
        "--dataset", "analytical",
        "--surface-bulk-scheme", "large_yeager",
        "--turbulence", "holtslag_boville",
        "--surface-large-yeager-neutral-width", "0",
        "--surface-large-yeager-dthv-width", "0.02",
        "--surface-large-yeager-cd-cutoff-width", "0.25",
    ])
    cfg = build_config_from_args(_postprocess_args(args, parser))
    assert cfg.surface_large_yeager_neutral_width == 0.0
    assert cfg.surface_large_yeager_dthv_width == 0.02
    assert cfg.surface_large_yeager_cd_cutoff_width == 0.25


def test_sat_adjust_rh_width_flag_flows_to_config():
    from legoesm.atmosphere.physics.microphysics._warm_rain import (
        SEGMENT_SAT_ADJUST_RH_WIDTH)
    parser = build_arg_parser()
    cfg_def = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical", "--convection", "tiedtke"]), parser))
    assert cfg_def.sat_adjust_rh_width == SEGMENT_SAT_ADJUST_RH_WIDTH
    cfg_hard = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "tiedtke", "--sat-adjust-rh-width", "0.0"]), parser))
    assert cfg_hard.sat_adjust_rh_width == 0.0


def test_cam_dew_limiter_round_trips():
    """--cam-dew-limiter and its band reach ExperimentConfig, survive the AMIP
    flat round-trip and are validated."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--cam-dew-limiter",
        "--cam-dew-limiter-rel-width", "0.0"]), parser))
    assert on.cam_dew_limiter is True and on.cam_dew_limiter_rel_width == 0.0
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert off.cam_dew_limiter is False and off.cam_dew_limiter_rel_width == 0.01
    back = ExperimentConfig.from_amip_config(on.to_amip_config())
    assert back.cam_dew_limiter is True and back.cam_dew_limiter_rel_width == 0.0
    for bad in (dict(cam_dew_limiter="true"), dict(cam_dew_limiter_rel_width=1.0)):
        with pytest.raises(ValueError, match="cam_dew_limiter"):
            ExperimentConfig(**bad).validate_strict()


@pytest.mark.parametrize("field", ["cloud_cam6_carried_cover", "surface_coupler_air"])
def test_cam6_step_order_flags_reach_the_config(field):
    parser = build_arg_parser()

    def value(*flags):
        return getattr(build_config_from_args(_postprocess_args(parser.parse_args(
            ["--dataset", "analytical", *flags]), parser)), field)

    assert value() is False and value("--" + field.replace("_", "-")) is True


def test_terrain_over_sea_needs_an_unfiltered_file():
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()

    def cfg(*flags):
        return build_config_from_args(_postprocess_args(parser.parse_args(
            ["--dataset", "analytical", *flags]), parser))
    assert cfg().topo_zero_over_sea is True
    keep = cfg("--no-topo-zero-over-sea", "--topography", "/dummy.nc", "--topo-smoothing", "0")
    assert keep.topo_zero_over_sea is False and "topo_zero_over_sea" not in _errors_of(keep)
    for bad in (dict(topo_smoothing=4), dict(topography="flat"), dict(geography="/dummy_geo.nc")):
        assert "topo_zero_over_sea=False keeps" in _errors_of(keep._replace(**bad)), bad
    assert ExperimentConfig().topo_zero_over_sea is True


def test_cam_dry_adjustment_round_trips():
    """--cam-dry-adjustment and its gate width reach ExperimentConfig, survive
    the AMIP flat round-trip and are validated."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--cam-dry-adjustment",
        "--cam-dry-adjustment-gate-width-k", "0.0"]), parser))
    assert on.cam_dry_adjustment is True and on.cam_dry_adjustment_gate_width_K == 0.0
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert off.cam_dry_adjustment is False and off.cam_dry_adjustment_gate_width_K == 0.1
    back = ExperimentConfig.from_amip_config(on.to_amip_config())
    assert back.cam_dry_adjustment is True and back.cam_dry_adjustment_gate_width_K == 0.0
    for bad in (dict(cam_dry_adjustment="true"), dict(cam_dry_adjustment_gate_width_K=-1.0)):
        with pytest.raises(ValueError, match="cam_dry_adjustment"):
            ExperimentConfig(**bad).validate_strict()


def test_ifs_methox_round_trips():
    """--ifs-methox reaches ExperimentConfig, the pipeline switch and the AMIP
    flat round-trip."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--ifs-methox"]), parser))
    assert on.ifs_methox is True
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert off.ifs_methox is False
    for flag in (True, False):
        cfg = ExperimentConfig(ifs_methox=flag)
        assert ExperimentConfig.from_amip_config(cfg.to_amip_config()).ifs_methox is flag


def test_rrtmgp_ghg_trcmix_width_reaches_the_config():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--rrtmgp-ghg-trcmix-width", "0"]), parser))
    assert cfg.rrtmgp_ghg_trcmix_width == 0.0


def test_cam6_h2o_ch4ox_file_round_trips():
    """--cam6-h2o-ch4ox-file reaches ExperimentConfig; unset = no source."""
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--cam6-h2o-ch4ox-file", "/x/h2o.nc"]), parser))
    assert on.cam6_h2o_ch4ox_file == "/x/h2o.nc"
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert off.cam6_h2o_ch4ox_file is None


def test_snow_on_prescribed_sea_ice_round_trips():
    """--sea-ice-albedo-scheme snow_ponds and its start file reach ExperimentConfig."""
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--sea-ice-albedo-scheme", "snow_ponds",
        "--sea-ice-snow-init-file", "/x/snow.npz"]), parser))
    assert (on.sea_ice_albedo_scheme, on.sea_ice_snow_init_file) == ("snow_ponds", "/x/snow.npz")
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert (off.sea_ice_albedo_scheme, off.sea_ice_snow_init_file) == ("auto", None)


def test_ifs_ozone_chem_round_trips():
    """--ifs-ozone-chem reaches ExperimentConfig and the AMIP round-trip."""
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--ifs-ozone-chem"]), parser))
    assert on.ifs_ozone_chem is True
    off = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert off.ifs_ozone_chem is False
    for flag in (True, False):
        cfg = ExperimentConfig(ifs_ozone_chem=flag)
        assert ExperimentConfig.from_amip_config(
            cfg.to_amip_config()).ifs_ozone_chem is flag


def test_bechtold_snow_refill_width_round_trip():
    from legoesm.atmosphere.physics.convection.config import BechtoldConfig
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _resolve_convection
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold",
        "--bechtold-snow-refill-width-kg-m2-s", "0.0"]), parser))
    assert cfg.bechtold_snow_refill_width_kg_m2_s == 0.0
    assert _resolve_convection(cfg)[1].snow_refill_width_kg_m2_s == 0.0
    d = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--convection", "bechtold"]), parser))
    assert d.bechtold_snow_refill_width_kg_m2_s is None
    assert (_resolve_convection(d)[1].snow_refill_width_kg_m2_s
            == BechtoldConfig().snow_refill_width_kg_m2_s)
    for bad in (-1.0, float("nan"), 1.0e-40, True):
        with pytest.raises(ValueError, match="bechtold_snow_refill_width_kg_m2_s"):
            ExperimentConfig(convection="bechtold",
                             bechtold_snow_refill_width_kg_m2_s=bad).validate_strict()
    with pytest.raises(ValueError, match="bechtold_snow_refill_width_kg_m2_s"):
        ExperimentConfig(convection="zhang_mcfarlane",
                         bechtold_snow_refill_width_kg_m2_s=1e-8).validate_strict()


@pytest.mark.parametrize("lpi,lfd", [(False, False), (True, False), (False, True), (True, True)])
def test_bechtold_icon_lightning_flags_round_trip(lpi, lfd):
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import convection_config_for

    parser = build_arg_parser()
    argv = ["--dataset", "analytical", "--convection", "bechtold",
            "--bechtold-ifs-variant", "icon", "--bechtold-use-ifs-ascent"]
    argv += [flag for flag, enabled in (("--bechtold-icon-lpi", lpi),
                                        ("--bechtold-icon-lfd", lfd)) if enabled]
    config = build_config_from_args(_postprocess_args(parser.parse_args(argv), parser))
    restored = ExperimentConfig.from_amip_config(config.to_amip_config())
    for cfg in (config, restored):
        assert cfg.bechtold_icon_lpi is lpi
        assert cfg.bechtold_icon_lfd is lfd
        leaf = convection_config_for(cfg).bechtold
        assert leaf.icon_lpi is lpi
        assert leaf.icon_lfd is lfd


@pytest.mark.parametrize("flag", ["bechtold_icon_lpi", "bechtold_icon_lfd"])
@pytest.mark.parametrize("convection,variant", [("bechtold", "openifs"), ("tiedtke", "icon")])
def test_bechtold_icon_lightning_requires_icon_bechtold(flag, convection, variant):
    from legoesm.driver.config import ExperimentConfig

    with pytest.raises(ValueError, match=rf"{flag}.*require.*bechtold.*icon"):
        ExperimentConfig(convection=convection, bechtold_use_ifs_ascent=True,
                         bechtold_ifs_variant=variant, microphysics="morrison",
                         **{flag: True}).validate_strict()


def test_sundqvist_deck_names_the_snow_refill_width():
    import pathlib
    import yaml
    from legoesm.atmosphere.physics.convection.config import BechtoldConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    path = (pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"
            / "amip_sundqvist_l36.yaml")
    deck = yaml.safe_load(path.read_text())
    assert (deck["bechtold_snow_refill_width_kg_m2_s"]
            == BechtoldConfig().snow_refill_width_kg_m2_s)
    # the row reaches the config through the real loader
    p = build_arg_parser()
    p.set_defaults(**load_yaml_config(path, p))
    cfg = build_config_from_args(p.parse_args([]))
    assert cfg.bechtold_snow_refill_width_kg_m2_s == 1.0e-8


def test_land_compute_precision_flag_flows_to_config():
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.land_compute_precision == "policy"
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-compute-precision", "fp64"]), parser))
    assert cfg_on.land_compute_precision == "fp64"


def test_microphysics_compute_precision_flag_flows_to_config():
    parser = build_arg_parser()
    cfg_off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg_off.microphysics_compute_precision == "policy"
    cfg_on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--microphysics-compute-precision", "fp64"]), parser))
    assert cfg_on.microphysics_compute_precision == "fp64"


def test_fp32_land64_micro64_deck_selects_fp64_land_and_micro():
    from pathlib import Path
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = (Path(__file__).resolve().parents[2] / "config" / "amip"
            / "amip_production_fp32_land64_micro64.yaml")
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(deck, parser))
    args = parser.parse_args([])
    assert args.precision == "fp32"
    assert args.land_compute_precision == "fp64"
    assert args.microphysics_compute_precision == "fp64"
    assert args.use_multilayer_land is True
    assert args.microphysics != "none"


@pytest.mark.parametrize("scheme,width,flux_width", [("sb", 1e-10, 1e-6), ("van_leer", 2e-10, 3e-6), ("van_leer", 0.0, 0.0), (None, 1e-10, 0.0)])
def test_tracer_vertical_flags_round_trip(scheme, width, flux_width):
    from legoesm.driver.config import experiment_config_to_dict, experiment_config_from_dict
    parser = build_arg_parser()
    args = _postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--grid-type", "latlon", "--discretization", "latlon_cgrid",
        "--tracer-van-leer-width", str(width), "--tracer-van-leer-flux-width", str(flux_width),
        *([] if scheme is None else ["--tracer-vertical-scheme", scheme])]), parser)
    cfg = build_config_from_args(args)
    assert cfg.dycore.tracer_vertical_scheme == scheme
    assert cfg.dycore.tracer_van_leer_flux_width == flux_width
    assert cfg.dycore.tracer_van_leer_width == width
    restored = experiment_config_from_dict(experiment_config_to_dict(cfg))
    assert restored.dycore.tracer_vertical_scheme == scheme
    assert restored.dycore.tracer_van_leer_flux_width == flux_width
    assert restored.dycore.tracer_van_leer_width == width
    with pytest.raises(ValueError, match="tracer_vertical_scheme"):
        cfg._replace(dycore=cfg.dycore._replace(tracer_vertical_scheme="typo")).validate_strict()
    for name in ("tracer_van_leer_width", "tracer_van_leer_flux_width"):
        for invalid in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=name):
                cfg._replace(dycore=cfg.dycore._replace(**{name: invalid})).validate_strict()



@pytest.mark.parametrize("deck,scheme", [("amip_production.yaml", "van_leer"),
                                         ("amip_production_latlon48.yaml", "sb")])
def test_production_decks_explicitly_select_tracer_smoothing(deck, scheme):
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    rows = load_yaml_config(str(_repo_root() / "config" / "amip" / deck), parser)
    assert rows["tracer_vertical_scheme"] == scheme
    assert rows["tracer_van_leer_width"] == 1e-10
    assert rows["tracer_van_leer_flux_width"] == 1e-6
    parser.set_defaults(**rows)
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    assert cfg.dycore.tracer_vertical_scheme == scheme
    assert cfg.dycore.tracer_van_leer_width == 1e-10
    assert cfg.dycore.tracer_van_leer_flux_width == 1e-6


@pytest.mark.parametrize("deck", ["amip_production.yaml", "amip_production_latlon48.yaml"])
def test_production_tracer_borrow_resolved_on(deck):
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(_repo_root() / "config" / "amip" / deck), parser))
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    assert cfg.dycore.mpas_conservative_tracer_clamp is True


@pytest.mark.parametrize("deck, sso", [
    ("amip_production_fv3duo_c24.yaml", "data/amip/sso_stdh_fv3duo_c24_cut2dx.nc"),
    ("amip_production_fv3duo_c48.yaml", "data/amip/sso_stdh_fv3duo_c48_cut2dx.nc"),
    ("amip_production.yaml", "/machine/default_sso.nc"),
])
def test_launcher_sso_default_never_replaces_a_decks_own_file(deck, sso):
    """The launchers pass the MPAS 2-deg subgrid orography as a machine
    DEFAULT; the duo decks name their two-cell-cutoff files and keep them."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    keys = load_yaml_config(str(_repo_root() / "config" / "amip" / deck), parser)
    parser.set_defaults(**keys, _config_keys=frozenset(keys))
    argv = _AMIP_DUMMY_PATHS + ["--default-subgrid-orography-file",
                                "/machine/default_sso.nc"]
    args = _postprocess_args(parser.parse_args(argv), parser, argv)
    assert build_config_from_args(args).subgrid_orography_path == sso


def _two_cell_cutoff_report(attrs, cell):
    """None when a file's recorded cutoff is two cells snapped down to its
    source sampling and the loader's scale guard accepts it on this grid."""
    from legoesm.grids.topography import _check_sso_scale_decomposition
    fine, cutoff = float(attrs["fine_res_deg"]), float(attrs["resolved_cutoff_deg"])
    if not 2 * cell - fine < cutoff <= 2 * cell:
        return f"cutoff {cutoff} is not two {cell}-deg cells at {fine}-deg sampling"
    if cutoff < float(attrs["block_deg"]):
        return "cutoff below the block"
    built = {k: float(attrs[k]) for k in ("block_deg", "fine_res_deg",
                                          "resolved_cutoff_deg")}
    return _check_sso_scale_decomposition(built, cell, "f.nc", "warn")


@pytest.mark.parametrize("res, cell", [(24, 3.454), (48, 1.727)])
def test_duo_sso_product_cutoff_is_two_cells(res, cell):
    """User 2026-11-15: resolved cutoff = two grid cells at C24 and C48. Reads
    the product the deck names (skips where it is not staged)."""
    import yaml
    import xarray as xr
    deck = yaml.safe_load((_repo_root() / "config" / "amip" /
                           f"amip_production_fv3duo_c{res}.yaml").read_text())
    path = _repo_root() / deck["subgrid_orography_file"]
    if not path.is_file():
        pytest.skip(f"{path} not staged")
    with xr.open_dataset(path) as ds:
        attrs = dict(ds.attrs)
    assert _two_cell_cutoff_report(attrs, cell) is None
    # planted violation: the old one-block, no-cutoff-like coarse cutoff
    assert _two_cell_cutoff_report({**attrs, "resolved_cutoff_deg": 4 * cell},
                                   cell) is not None


def test_no_deck_can_set_ml_pipeline(tmp_path):
    """The pipeline exemption is for ML entry points only: a deck key is refused."""
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = tmp_path / "deck.yaml"
    deck.write_text("ml_pipeline: true\n")
    with pytest.raises((SystemExit, ValueError, KeyError)):
        load_yaml_config(str(deck), build_arg_parser())


def test_land_prescribed_flags_flow_to_config():
    """--land-prescribed-{channels,flux-file,ice-sheet-bulk-sensible,
    ice-sheet-z0-m} round-trip; unset = off / auto / the config default."""
    parser = build_arg_parser()
    d = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert d.land_prescribed_channels == "off"
    assert d.land_prescribed_flux_file == ""
    assert d.land_prescribed_ice_sheet_bulk_sensible is None
    assert d.land_prescribed_ice_sheet_z0_m == 0.0024
    assert d.land_prescribed_z0_m is None
    assert d.land_prescribed_phase_width_K == 1.0
    action = next(a for a in parser._actions
                  if a.dest == "land_prescribed_ice_sheet_bulk_sensible")
    assert "Unset = retain the file's sensible heat" in action.help
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--land-prescribed-channels", "ts_lh",
        "--land-prescribed-flux-file", "/x/presc.nc",
        "--land-prescribed-z0-m", "0.1",
        "--land-prescribed-phase-width-k", "0.5",
        "--no-land-prescribed-ice-sheet-bulk-sensible",
        "--land-prescribed-ice-sheet-z0-m", "0.001"]), parser))
    assert cfg.land_prescribed_channels == "ts_lh"
    assert cfg.land_prescribed_flux_file == "/x/presc.nc"
    assert cfg.land_prescribed_z0_m == 0.1
    assert cfg.land_prescribed_phase_width_K == 0.5
    assert cfg.land_prescribed_ice_sheet_bulk_sensible is False
    assert cfg.land_prescribed_ice_sheet_z0_m == 0.001
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical",
        "--land-prescribed-ice-sheet-bulk-sensible"]), parser))
    assert on.land_prescribed_ice_sheet_bulk_sensible is True
    with pytest.raises(SystemExit):
        parser.parse_args(["--land-prescribed-channels", "fluxes"])


def test_prescribed_land_deck_selects_the_feature_explicitly():
    """config/amip/amip_prescribed_land.yaml: the MPAS production atmosphere
    with no land model and every prescribed-land choice named in the deck."""
    import yaml
    from legoesm.driver.run_config_yaml import load_yaml_config
    path = _repo_root() / "config" / "amip" / "amip_prescribed_land.yaml"
    deck = yaml.safe_load(path.read_text())
    for k in ("land_prescribed_channels", "land_prescribed_flux_file",
              "land_prescribed_ice_sheet_bulk_sensible",
              "land_prescribed_ice_sheet_z0_m", "use_multilayer_land",
              "slab_land_active"):
        assert k in deck, k
    parser = build_arg_parser()
    keys = load_yaml_config(str(path), parser)
    parser.set_defaults(**keys, _config_keys=frozenset(keys))
    argv = _AMIP_DUMMY_PATHS + ["--land-mask-file", "/dummy/lsm.nc",
                                "--surfdata", "/dummy/sd.nc"]
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(argv), parser, argv))
    assert cfg.land_prescribed_channels == "ts_fluxes"
    assert cfg.land_prescribed_ice_sheet_bulk_sensible is True
    assert cfg.use_multilayer_land is False and cfg.slab_land_active is False
    assert cfg.grid.grid_type in ("voronoi", "mpas")
    cfg.validate_strict()


def test_two_leaf_implicit_ground_flux_is_accepted_over_every_snowpack():
    """The implicit ground flux (default on) works over the bulk snowpack, with and
    without its thermal layer, and over snow layers."""
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--use-multilayer-land",
            "--land-surface-scheme", "two_leaf"]
    build = lambda *flags: build_config_from_args(
        _postprocess_args(parser.parse_args(base + list(flags)), parser))
    for snow in (["--land-snow-insulation"], ["--land-snow-scheme", "layered"]):
        cfg = build(*snow)
        assert cfg.land_canopy_implicit_ground_flux is None                # the scheme's default, on
        assert "implicit_ground_flux" not in _errors_of(cfg)


def test_spectral_production_selects_continuity_paired_sb():
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    rows = load_yaml_config(str(_repo_root() / "config/amip/amip_production_spectral_t31.yaml"), parser)
    assert rows["tracer_vertical_scheme"] == "sb"
    parser.set_defaults(**rows)
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    cfg.validate_strict()
    assert cfg.dycore.tracer_vertical_scheme == "sb"


def test_positivity_condensate_from_vapour_flag_flows_to_config():
    """--positivity-condensate-from-vapour round-trips to DycoreConfig
    (default ON, owner decision 2026-11-20; --no- restores the legacy borrow)."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg.dycore.positivity_condensate_from_vapour is True
    cfg_no = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--no-positivity-condensate-from-vapour",
    ]), parser))
    assert cfg_no.dycore.positivity_condensate_from_vapour is False


def test_mpas_vert_ppm_flags_flow_to_config():
    """--mpas-vert-advection-scheme ppm and --mpas-vert-ppm-limiter-sharpness
    round-trip into DycoreConfig; ppm runs under legacy and as83 on hybrid, not
    under sb81_theta, and the sharpness must be > 0 (inf = CAM-FV's hard limiter)."""
    parser = build_arg_parser()
    hyb = ["--dataset", "analytical", "--grid-type", "voronoi",
           "--discretization", "mpas", "--vertical-coord", "hybrid",
           "--vertical-form", "legacy"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        hyb + ["--mpas-vert-advection-scheme", "ppm"]), parser))
    assert cfg.dycore.mpas_vert_advection_scheme == "ppm"
    assert cfg.dycore.mpas_vert_ppm_limiter_sharpness == 1.0e4
    cfg.validate_strict()
    cfg._replace(dycore=cfg.dycore._replace(vertical_form="auto")).validate_strict()  # as83
    with pytest.raises(ValueError, match="as83, as83_logmean and legacy vertical forms"):
        cfg._replace(dycore=cfg.dycore._replace(vertical_form="sb81_theta")).validate_strict()
    cfg_inf = build_config_from_args(_postprocess_args(parser.parse_args(
        hyb + ["--mpas-vert-advection-scheme", "ppm",
               "--mpas-vert-ppm-limiter-sharpness", "inf"]), parser))
    assert cfg_inf.dycore.mpas_vert_ppm_limiter_sharpness == float("inf")
    cfg_inf.validate_strict()
    cfg_bad = build_config_from_args(_postprocess_args(parser.parse_args(
        hyb + ["--mpas-vert-advection-scheme", "ppm",
               "--mpas-vert-ppm-limiter-sharpness", "0"]), parser))
    with pytest.raises(ValueError, match="mpas_vert_ppm_limiter_sharpness"):
        cfg_bad.validate_strict()
    cfg_sig = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--grid-type", "voronoi",
         "--discretization", "mpas", "--vertical-coord", "sigma",
         "--mpas-vert-advection-scheme", "ppm"]), parser))
    with pytest.raises(ValueError, match="HYBRID vertical transport"):
        cfg_sig.validate_strict()


def test_tracer_vertical_scheme_ppm_flows_to_config():
    """--tracer-vertical-scheme ppm reaches the MPAS dycore config on the hybrid
    lane with the temperature scheme left alone; refused on sigma and off MPAS."""
    from legoesm.driver.config import resolve_tracer_vertical_scheme
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--grid-type", "voronoi",
            "--discretization", "mpas", "--tracer-vertical-scheme", "ppm"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--vertical-coord", "hybrid"]), parser))
    assert (cfg.dycore.tracer_vertical_scheme, cfg.dycore.mpas_vert_advection_scheme) == ("ppm", "sb")
    cfg.validate_strict()
    assert resolve_tracer_vertical_scheme(
        "ppm", "mpas_primitive_equations", mpas_vert_advection_scheme="sb") == "ppm"
    with pytest.raises(ValueError, match="MPAS lane only"):
        resolve_tracer_vertical_scheme(
            "ppm", "latlon_cgrid_primitive_equations", mpas_vert_advection_scheme="sb")
    sig = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--vertical-coord", "sigma"]), parser))
    with pytest.raises(ValueError, match="needs a hybrid vertical_coord"):
        sig.validate_strict()


def test_mpas_third_order_tracer_transport_flows_to_config():
    """--mpas-tracer-horizontal-scheme flux_fct3 and its coefficient reach the MPAS
    dycore config; the coefficient is bounded and refused where nothing reads it."""
    from legoesm.parallel.voronoi_mpi import required_halo_depth
    parser = build_arg_parser()

    def cfg(*extra, disc=("--grid-type", "voronoi", "--discretization", "mpas")):
        return build_config_from_args(_postprocess_args(parser.parse_args(
            ["--dataset", "analytical", *disc, "--vertical-coord", "hybrid", *extra]), parser))

    third, coef = ("--mpas-tracer-horizontal-scheme", "flux_fct3"), "--mpas-tracer-coef-3rd-order"
    on = cfg(*third)
    assert (on.dycore.mpas_tracer_horizontal_scheme, on.dycore.mpas_tracer_coef_3rd_order) == (
        "flux_fct3", 1.0)
    on.validate_strict()
    quarter = cfg(*third, coef, "0.25")
    assert quarter.dycore.mpas_tracer_coef_3rd_order == 0.25
    quarter.validate_strict()
    assert [required_halo_depth(s) for s in ("advective", "flux_fct", "flux_fct3")] == [2, 3, 3]
    for match, bad in (
            (r"in \[0, 1\]", cfg(*third, coef, "1.5")), (r"in \[0, 1\]", cfg(*third, coef, "nan")),
            ("silently inert", cfg("--mpas-tracer-horizontal-scheme", "flux_fct", coef, "0.25")),
            ("shared PE core only", cfg("--vertical-form", "legacy", *third)),
            ("shared PE core only", cfg(*third, disc=(
                "--grid-type", "latlon", "--discretization", "latlon_cgrid")))):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_mpas_third_order_theta_flows_to_config():
    """--mpas-theta-horizontal-scheme mpas3 reaches the MPAS dycore config; refused off
    the as83 forms, off MPAS and without the energy fixer."""
    parser = build_arg_parser()

    def cfg(*extra, disc=("--grid-type", "voronoi", "--discretization", "mpas")):
        return build_config_from_args(_postprocess_args(parser.parse_args(
            ["--dataset", "analytical", *disc, "--vertical-coord", "hybrid", *extra]), parser))

    third = ("--mpas-theta-horizontal-scheme", "mpas3")
    assert cfg().dycore.mpas_theta_horizontal_scheme == "form"
    on = cfg(*third, "--mpas-tracer-coef-3rd-order", "0.25")
    assert on.dycore.mpas_theta_horizontal_scheme == "mpas3"
    on.validate_strict()
    for match, bad in (
            ("wired into the as83", cfg("--vertical-form", "sb81_theta", *third)),
            ("shared PE core only", cfg(*third, disc=(
                "--grid-type", "latlon", "--discretization", "latlon_cgrid"))),
            ("requires energy_fixer=True", on._replace(dycore=on.dycore._replace(energy_fixer=False)))):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


def test_mpas_wind_vertical_scheme_flows_to_config():
    """--mpas-wind-vertical-scheme ppm reaches the MPAS dycore config; refused on
    sigma, on the legacy form, off MPAS and without the energy fixer."""
    parser = build_arg_parser()

    def cfg(*extra, disc=("--grid-type", "voronoi", "--discretization", "mpas")):
        return build_config_from_args(_postprocess_args(parser.parse_args(
            ["--dataset", "analytical", *disc, *extra]), parser))

    ppm = ("--mpas-wind-vertical-scheme", "ppm")
    assert cfg("--vertical-coord", "hybrid").dycore.mpas_wind_vertical_scheme == "form"
    on = cfg("--vertical-coord", "hybrid", *ppm)
    assert on.dycore.mpas_wind_vertical_scheme == "ppm"
    on.validate_strict()
    for match, bad in (
            ("needs a hybrid vertical_coord", cfg("--vertical-coord", "sigma", *ppm)),
            ("shared PE core only", cfg("--vertical-coord", "hybrid", "--vertical-form", "legacy", *ppm)),
            ("shared PE core only", cfg("--vertical-coord", "hybrid", *ppm, disc=(
                "--grid-type", "latlon", "--discretization", "latlon_cgrid"))),
            ("requires energy_fixer=True", on._replace(dycore=on.dycore._replace(energy_fixer=False)))):
        with pytest.raises(ValueError, match=match):
            bad.validate_strict()


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_mpas_nu_vert4_tracer_rejects_invalid(bad):
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--grid-type", "voronoi",
         "--discretization", "mpas", "--mpas-nu-vert4-tracer", bad]), parser))
    with pytest.raises(ValueError, match="mpas_nu_vert4_tracer"):
        cfg.validate_strict()


def test_clubb_mf_flag_reaches_the_turbulence_config():
    """--clubb-mf round-trips to TurbulenceConfig.clubb_mf; default off; refused
    without prognostic CLUBB."""
    import pytest
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.atmosphere.physics.turbulence.integration import (
        materialize_sub_config,
    )

    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--turbulence", "clubb",
            "--clubb-prognostic"]
    cfg_plain = build_config_from_args(_postprocess_args(
        parser.parse_args(base), parser))
    assert cfg_plain.clubb_mf is False
    assert materialize_sub_config(turbulence_config_for(cfg_plain)).clubb_mf is False
    cfg_on = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--clubb-mf"]), parser))
    assert cfg_on.clubb_mf is True
    assert turbulence_config_for(cfg_on).clubb_mf is True
    diag = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--turbulence", "clubb", "--clubb-mf"]), parser))
    with pytest.raises(ValueError, match="clubb_prognostic"):
        turbulence_config_for(diag)


def test_clubb_mf_cldfrac_fac_flag_reaches_the_cloud_config():
    """--cloud-clubb-mf-cldfrac-fac round-trips to CloudConfig.mf_cldfrac_fac
    (unset = CAM7's 10); refused without clubb_mf + cam6_clubb and outside the
    spec bounds 1..20 (vote 2026-11-24)."""
    import pytest
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.model_driver import _standalone_cloud_config

    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--turbulence", "clubb", "--clubb-prognostic",
            "--clubb-mf"]
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--cloud-clubb-mf-cldfrac-fac", "3.5"]), parser))
    assert cfg.cloud_clubb_mf_cldfrac_fac == 3.5
    assert build_config_from_args(_postprocess_args(
        parser.parse_args(base), parser)).cloud_clubb_mf_cldfrac_fac is None
    assert _standalone_cloud_config(cfg, "cam6_clubb").mf_cldfrac_fac == 3.5
    assert _standalone_cloud_config(
        cfg._replace(cloud_clubb_mf_cldfrac_fac=None), "cam6_clubb").mf_cldfrac_fac == 10.0
    for bad in (dict(cloud_clubb_mf_cldfrac_fac=3.5),
                dict(cloud_clubb_mf_cldfrac_fac=25.0, clubb_mf=True,
                     cloud_scheme="cam6_clubb")):
        with pytest.raises(ValueError, match="cloud_clubb_mf_cldfrac_fac"):
            ExperimentConfig()._replace(**bad).validate_strict()
    for edge in (1.0, 20.0):  # spec bounds are inclusive
        try:
            ExperimentConfig()._replace(
                cloud_clubb_mf_cldfrac_fac=edge, clubb_mf=True,
                cloud_scheme="cam6_clubb").validate_strict()
        except ValueError as e:
            assert "cloud_clubb_mf_cldfrac_fac" not in str(e)


def test_clubb_mf_alphturb_flag_reaches_the_clubb_config():
    """--clubb-mf-alphturb round-trips to CLUBBConfig.mf_alphturb (unset = 0,
    off); refused without clubb_mf and outside 0..6 (vote 2026-11-24)."""
    import pytest
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--turbulence", "clubb", "--clubb-prognostic",
            "--clubb-mf"]
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(base + ["--clubb-mf-alphturb", "3"]), parser))
    assert cfg.clubb_mf_alphturb == 3.0
    assert turbulence_config_for(cfg).clubb.mf_alphturb == 3.0
    plain = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert plain.clubb_mf_alphturb is None
    tc = turbulence_config_for(plain)
    assert tc.clubb is None or tc.clubb.mf_alphturb == 0.0
    for bad in (dict(clubb_mf_alphturb=3.0), dict(clubb_mf_alphturb=7.0, clubb_mf=True)):
        with pytest.raises(ValueError, match="clubb_mf_alphturb"):
            ExperimentConfig()._replace(**bad).validate_strict()
    for edge in (0.0, 6.0):
        try:
            ExperimentConfig()._replace(clubb_mf_alphturb=edge, clubb_mf=True).validate_strict()
        except ValueError as e:
            assert "clubb_mf_alphturb" not in str(e)
def test_physics_module_checkpoint_flag_flows_to_config():
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    off = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--no-physics-module-checkpoint"]), parser))
    assert on.physics_module_checkpoint is True
    assert off.physics_module_checkpoint is False
    # a quoted YAML "false" reaches the config as a str (truthy); refuse it
    with pytest.raises(ValueError, match="physics_module_checkpoint must be a bool"):
        on._replace(physics_module_checkpoint="false").validate_strict()


def test_mpas_rrtmgp_fp32_flag_flows_to_config():
    parser = build_arg_parser()
    on = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    off = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--no-mpas-rrtmgp-fp32"]), parser))
    assert on.mpas_rrtmgp_fp32 is True
    assert off.mpas_rrtmgp_fp32 is False
    with pytest.raises(ValueError, match="mpas_rrtmgp_fp32 must be a bool"):
        on._replace(mpas_rrtmgp_fp32="false").validate_strict()


def test_batched_gradient_switches_follow_the_previous_last_field():
    """The two switches were appended after ``cfc12_pptv``, so positional
    construction of every field up to it is unchanged; later fields may follow."""
    from legoesm.driver.config import ExperimentConfig
    fields = ExperimentConfig._fields
    i = fields.index("cfc12_pptv")
    assert fields[i + 1:i + 3] == ("physics_module_checkpoint",
                                   "mpas_rrtmgp_fp32")


def test_mpas_ps_hyperdiff_scale_cli_round_trip_and_validation():
    """--mpas-ps-hyperdiff-scale reaches DycoreConfig; the default stays 1.0
    (unchanged behaviour); non-finite / negative values and a non-default
    value off the hydrostatic MPAS dycore are refused."""
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    assert DycoreConfig().mpas_ps_hyperdiff_scale == 1.0
    parser = build_arg_parser()
    assert build_config_from_args(
        parser.parse_args([])).dycore.mpas_ps_hyperdiff_scale == 1.0
    for text, want in (("0", 0.0), ("0.5", 0.5)):
        args = parser.parse_args(["--mpas-ps-hyperdiff-scale", text])
        assert build_config_from_args(args).dycore.mpas_ps_hyperdiff_scale == want
    grid = GridConfig(grid_type="mpas", vertical_coord="sigma", nlev=36, resolution=6)
    mpas = dict(discretization="mpas")
    for ok in (0.0, 0.5, 1.0, 2.0):
        ExperimentConfig(dycore=DycoreConfig(mpas_ps_hyperdiff_scale=ok, **mpas),
                         grid=grid).validate_strict()
    for bad in (-1.0, "1.0", True, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="mpas_ps_hyperdiff_scale"):
            ExperimentConfig(dycore=DycoreConfig(mpas_ps_hyperdiff_scale=bad, **mpas),
                             grid=grid).validate_strict()
    # Silently-inert refusal off the one lane that consumes it; the default
    # 1.0 is accepted there.
    for lane in (dict(discretization="cdgrid"),
                 dict(**mpas, model_type="nonhydrostatic")):
        with pytest.raises(ValueError, match="mpas_ps_hyperdiff_scale"):
            ExperimentConfig(dycore=DycoreConfig(mpas_ps_hyperdiff_scale=0.0, **lane),
                             grid=grid).validate_strict()

    def _own_errors(dc):
        try:
            ExperimentConfig(dycore=dc, grid=grid).validate_strict()
        except ValueError as exc:
            return [ln for ln in str(exc).splitlines()
                    if "mpas_ps_hyperdiff_scale" in ln]
        return []
    assert _own_errors(DycoreConfig(**mpas, model_type="nonhydrostatic")) == []


def test_mpas_ps_hyperdiff_scale_reaches_the_dycore_and_only_surface_pressure():
    """Production deck -> config -> the dycore the run steps: by default the
    surface-pressure hyperdiffusion coefficient equals the momentum one (the
    value before the switch existed); the scale multiplies it alone."""
    from legoesm.driver.component_factory import (compute_diffusion,
                                                  create_atmosphere_dycore)
    from legoesm.driver.run_config_yaml import load_yaml_config
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.grids.voronoi import create_voronoi_mesh
    deck = _repo_root() / "config" / "amip" / "amip_production.yaml"
    parser = build_arg_parser()
    values = load_yaml_config(str(deck), parser)
    assert values["mpas_ps_hyperdiff_scale"] == 1.0
    parser.set_defaults(**values)
    cfg = build_config_from_args(parser.parse_args([]))
    assert cfg.dycore.mpas_ps_hyperdiff_scale == 1.0    # B20/B21: deck selects the retained setting
    mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    nu4 = compute_diffusion(mesh, cfg.dycore).hyperdiff
    assert nu4 > 0.0                                    # non-vacuous

    def built(scale):
        c = cfg._replace(dycore=cfg.dycore._replace(mpas_ps_hyperdiff_scale=scale))
        return create_atmosphere_dycore(c, mesh, make_cam6_l32_levels()).config
    default = create_atmosphere_dycore(cfg, mesh, make_cam6_l32_levels()).config
    assert default.nu_del4 == default.nu_del4_ps == nu4
    off, half = built(0.0), built(0.5)
    assert off.nu_del4_ps == 0.0 and off.nu_del4 == nu4
    assert half.nu_del4_ps == pytest.approx(0.5 * nu4, rel=1e-12)
    assert half.nu_del4 == nu4
# ------------------------------------------------------------- physics_gradient
_PG_FULL = {"freeze_modules": ["radiation"], "stop_condensate": True,
            "stop_carries": ["clubb_moments"], "stop_sites": ["cloud_properties"],
            "kernel_backward": [["morrison", "frozen"]], "param_partials": False}


def _pg_resolved(cfg):
    from legoesm.driver.physics_pipeline import physics_gradient_config_for
    return physics_gradient_config_for(cfg)


def test_physics_gradient_default_is_the_exact_derivative():
    from legoesm.atmosphere.physics.gradient import PhysicsGradientConfig
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert cfg.physics_gradient is None
    assert _pg_resolved(cfg) == PhysicsGradientConfig()


def test_physics_gradient_cli_json_flows_to_config_and_round_trips():
    import json

    from legoesm.atmosphere.physics.gradient import PhysicsGradientConfig
    from legoesm.driver.config import (
        experiment_config_from_dict,
        experiment_config_to_dict,
    )
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--physics-gradient", json.dumps(_PG_FULL)]), parser))
    assert cfg.physics_gradient == _PG_FULL          # plain data on the config
    assert _pg_resolved(cfg) == PhysicsGradientConfig(
        freeze_modules=("radiation",), stop_condensate=True,
        stop_carries=("clubb_moments",), stop_sites=("cloud_properties",),
        kernel_backward=(("morrison", "frozen"),), param_partials=False)
    # the JSON checkpoint form keeps the mapping as written (lists stay lists)
    back = experiment_config_from_dict(json.loads(json.dumps(experiment_config_to_dict(cfg))))
    assert back.physics_gradient == _PG_FULL
    assert _pg_resolved(back) == _pg_resolved(cfg)


def test_physics_gradient_yaml_mapping_flows_to_config(tmp_path):
    from legoesm.atmosphere.physics.gradient import PhysicsGradientConfig
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = tmp_path / "pg.yaml"
    deck.write_text("dataset: analytical\n"
                    "physics_gradient:\n"
                    "  stop_condensate: true\n"
                    "  stop_sites: [cloud_properties]\n"
                    "  kernel_backward: [[clubb, frozen], [morrison, exact]]\n")
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([]), parser))
    assert _pg_resolved(cfg) == PhysicsGradientConfig(
        stop_condensate=True, stop_sites=("cloud_properties",),
        kernel_backward=(("clubb", "frozen"), ("morrison", "exact")))


def test_physics_gradient_unknown_names_are_refused():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    with pytest.raises(ValueError, match="unknown key"):
        _pg_resolved(cfg._replace(physics_gradient={"freeze_module": ["radiation"]}))
    with pytest.raises(ValueError, match="unknown"):
        _pg_resolved(cfg._replace(physics_gradient={"freeze_modules": ["rad"]}))
    with pytest.raises(ValueError, match="mapping"):
        _pg_resolved(cfg._replace(physics_gradient=["radiation"]))
    # validate_strict carries the same refusal
    with pytest.raises(ValueError, match="freeze_modules"):
        cfg._replace(physics_gradient={"freeze_modules": ["rad"]}).validate_strict()


def test_physics_gradient_refused_off_the_column_lane():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))   # default FV lane
    assert not cfg.dycore.column_lane and cfg.grid.grid_type != "mpas"
    with pytest.raises(ValueError, match="column lane only"):
        cfg._replace(physics_gradient={"stop_condensate": True}).validate_strict()
    # an explicitly default mapping is not a selection and passes the lane check
    errs = []
    try:
        cfg._replace(physics_gradient={"stop_condensate": False}).validate_strict()
    except ValueError as exc:
        errs = [e for e in str(exc).splitlines() if "column lane only" in e]
    assert errs == []


def test_physics_gradient_frozen_module_without_a_scheme_is_refused_early():
    """validate_strict (before IC load / mesh build) refuses a frozen module
    whose scheme is 'none'; the physics build would refuse it too, but late."""
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--column-lane", "--turbulence", "none",
        "--physics-gradient", '{"freeze_modules": ["turbulence"]}']), parser))
    with pytest.raises(ValueError, match="nothing to freeze"):
        cfg.validate_strict()


def test_dynamics_only_gradient_deck_freezes_every_module():
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser = build_arg_parser()
    deck = _repo_root() / "config" / "amip" / "amip_production_dynamics_only_gradient.yaml"
    defaults = load_yaml_config(str(deck), parser)
    parser.set_defaults(**defaults)
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    assert set(_pg_resolved(cfg).freeze_modules) == {
        "radiation", "convection", "turbulence", "microphysics", "gravity_wave_drag"}
    assert cfg.grid.grid_type == "mpas"


def test_physics_gradient_refuses_the_lossy_legacy_export():
    parser = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    with pytest.raises(ValueError, match="physics_gradient"):
        cfg._replace(physics_gradient={"stop_condensate": True}).to_amip_config()


def test_icon_koe_cli_round_trip_and_cadence_guard():
    parser = build_arg_parser()
    opts = ["--dataset", "analytical", "--turbulence", "icon_turb",
            "--clouds", "icon_koe", "--radiation", "rrtmgp"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(opts), parser))
    cfg.validate_strict()
    assert cfg.cloud_scheme == "icon_koe"
    assert cfg.turbulence == "icon_turb"
    cfg._replace(rad_update_steps=2).validate_strict()


def test_thompson_block_from_flag_and_deck(tmp_path):
    """The form of microphysics=thompson arrives from --thompson and from a nested block of
    --config; the default is the smooth form, an unknown form is refused."""
    from legoesm.atmosphere.physics.microphysics.config import ThompsonConfig
    from legoesm.driver.run_config_yaml import load_yaml_config

    base = ["--dataset", "analytical", "--microphysics", "thompson", "--grid-type", "mpas"]

    def config(parser, argv):
        return build_config_from_args(_postprocess_args(parser.parse_args(argv), parser))

    assert config(build_arg_parser(), base).thompson is None and ThompsonConfig().smoothing == "smooth"
    cfg = config(build_arg_parser(), [*base, "--thompson", '{"smoothing": "wrf"}'])
    assert cfg.thompson == ThompsonConfig(smoothing="wrf")
    deck = tmp_path / "thompson.yaml"
    deck.write_text("thompson:\n  smoothing: wrf\n")
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    assert config(parser, base).thompson == cfg.thompson
    with pytest.raises(ValueError, match="must be 'smooth', 'wrf'"):
        cfg._replace(thompson=ThompsonConfig(smoothing="exact")).validate_strict()
    with pytest.raises(ValueError, match="requires microphysics='thompson'"):
        cfg._replace(microphysics="kessler").validate_strict()
    null = config(build_arg_parser(), [*base, "--thompson", '{"cloud_sedimentation_to_precip": null}'])
    with pytest.raises(ValueError, match="cloud_sedimentation_to_precip must be True or False"):
        null.validate_strict()


def test_thompson_aerosol_block_from_flag_and_deck(tmp_path):
    """The seeding options arrive from --thompson-aerosol and from a nested
    block of --config; an unknown option raises."""
    from legoesm.driver.run_config_yaml import load_yaml_config

    block = {"nifa_layer_source": 20.0, "nifa_layer_p_top_pa": 85000.0,
             "nifa_layer_p_bottom_pa": 92500.0}
    base = ["--dataset", "analytical", "--microphysics", "thompson_aerosol", "--grid-type", "mpas"]

    def config(parser, argv):
        return build_config_from_args(_postprocess_args(parser.parse_args(argv), parser))

    cfg = config(build_arg_parser(), [*base, "--thompson-aerosol", json.dumps(block)])
    assert {k: getattr(cfg.thompson_aerosol, k) for k in block} == block
    assert config(build_arg_parser(), base).thompson_aerosol is None
    deck = tmp_path / "seeding.yaml"
    deck.write_text("thompson_aerosol:\n" + "".join(f"  {k}: {v}\n" for k, v in block.items()))
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    assert config(parser, base).thompson_aerosol == cfg.thompson_aerosol
    with pytest.raises(ValueError, match="nifa_rate"):
        config(build_arg_parser(), [*base, "--thompson-aerosol", '{"nifa_rate": 1.0}'])


def test_amip_icon_turb_deck_loads_and_validates():
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.driver.run_config_yaml import load_yaml_config

    folder = _repo_root() / "config" / "amip"
    parser = build_arg_parser()
    source = load_yaml_config(str(folder / "amip_sundqvist_l36.yaml"), parser)
    deck = load_yaml_config(str(folder / "amip_icon_turb.yaml"), parser)
    removed = {"clubb_prognostic", "clubb_trop_cloud_top_press"}
    assert set(source) - set(deck) == removed
    assert set(deck) - set(source) == set()
    assert {key: value for key, value in deck.items() if value != source[key]} == {
        "turbulence": "icon_turb", "clouds": "icon_koe",
    }
    parser.set_defaults(**deck)
    args = _postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser)
    cfg = build_config_from_args(args)
    cfg.validate_strict()
    assert cfg.turbulence == "icon_turb"
    assert cfg.cloud_scheme == "icon_koe"
    assert turbulence_config_for(cfg).scheme == "icon_turb"
    with pytest.raises(ValueError, match="clubb_prognostic=True requires turbulence='clubb'"):
        turbulence_config_for(cfg._replace(clubb_prognostic=source["clubb_prognostic"]))
    with pytest.raises(ValueError, match="clubb_trop_cloud_top_press is a CLUBB field"):
        cfg._replace(
            clubb_trop_cloud_top_press=source["clubb_trop_cloud_top_press"]
        ).validate_strict()


def test_latlon_default_convection_is_kain_fritsch():
    """#2781: a lat-lon run nobody picked convection for gets kain_fritsch
    (Tiedtke, the global default, needs pure sigma); an explicit flag, a
    config-file key, other grids and argv=None callers are untouched."""
    from scripts.run.run_amip import LATLON_DEFAULT_CONVECTION

    def conv(argv, pass_argv=True, config_keys=None):
        p = build_arg_parser()
        a = p.parse_args(argv)
        if config_keys is not None:
            a._config_keys = frozenset(config_keys)
        return _postprocess_args(a, p, argv if pass_argv else None).convection

    assert LATLON_DEFAULT_CONVECTION == "kain_fritsch"
    assert conv(["--grid-type", "latlon"]) == "kain_fritsch"
    assert conv(["--grid-type", "latlon", "--convection", "tiedtke"]) == "tiedtke"
    assert conv(["--grid-type", "latlon", "--convection=sbm"]) == "sbm"
    # argparse abbreviations are explicit choices too (codex r1)
    assert conv(["--grid-type", "latlon", "--convectio", "sbm"]) == "sbm"
    assert conv(["--grid-type", "latlon", "--convectio=tiedtke"]) == "tiedtke"
    assert conv(["--grid-type", "latlon"], config_keys={"convection"}) == "tiedtke"
    assert conv(["--grid-type", "latlon"], pass_argv=False) == "tiedtke"
    assert conv(["--grid-type", "cubed_sphere"]) == "tiedtke"


def test_minor_halogen_flags_reach_rrtmgp():
    """--hcfc22/ccl4/cf4-pptv flow to the RRTMGP config; unset = the former
    present-day constants (240 / 75 / 85 pptv)."""
    from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment

    parser = build_arg_parser()

    def rad(argv):
        r = rrtmgp_config_from_experiment(build_config_from_args(_postprocess_args(
            parser.parse_args(["--dataset", "analytical", *argv]), parser)))
        return r.hcfc22_pptv, r.ccl4_pptv, r.cf4_pptv, r.cfc11_pptv, r.cfc12_pptv

    assert rad([]) == (240.0, 75.0, 85.0, 220.0, 500.0)
    assert rad(["--hcfc22-pptv", "0", "--ccl4-pptv", "0.025", "--cf4-pptv", "34.05",
                "--cfc11-pptv", "1.5", "--cfc12-pptv", "3"]) == (0.0, 0.025, 34.05, 1.5, 3.0)


def test_icon_kessler_deck_and_cli():
    from legoesm.driver.physics_pipeline import _resolve_microphysics
    from legoesm.driver.model_driver import _spectral_micro_config
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import _resolve_land_model

    parser = build_arg_parser()
    assert parser.get_default("kessler_variant") == "escomp"
    argv = ["--dataset", "analytical", "--microphysics", "kessler",
            "--kessler-variant", "icon", "--grid-type", "mpas", "--discretization", "mpas"]
    by_cli = build_config_from_args(_postprocess_args(parser.parse_args(argv), parser, argv))
    by_cli.validate_strict()
    assert (by_cli.microphysics, by_cli.kessler_variant) == ("kessler", "icon")
    assert _spectral_micro_config(by_cli).kessler.variant == "icon"

    root = _repo_root() / "config" / "icon_port"
    rows = load_yaml_config(str(root / "amip_icon_kessler.yaml"), parser)
    stage1 = load_yaml_config(str(root / "amip_icon_cloudice.yaml"), parser)
    assert rows == dict(stage1, microphysics="kessler", kessler_variant="icon")
    parser.set_defaults(**rows, _config_keys=frozenset(rows))
    argv = _AMIP_DUMMY_PATHS + ["--clm-surfdata-path", "/dummy/surfdata.nc",
                               "--land-mask-file", "/dummy/lsm.nc"]
    args = parser.parse_args(argv)
    _resolve_land_model(args, parser, argv)
    by_deck = build_config_from_args(_postprocess_args(args, parser, argv))
    by_deck.validate_strict()
    kernel, cfg = _resolve_microphysics(by_deck)
    assert by_deck.microphysics == "kessler"
    assert cfg.variant == "icon"
    assert kernel.__name__ == "kessler_microphysics"

    argv += ["--kessler-variant", "escomp"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(argv), parser, argv))
    assert _resolve_microphysics(cfg)[1].variant == "escomp"

    with pytest.raises(ValueError, match="requires microphysics='kessler'"):
        by_deck._replace(microphysics="sundqvist").validate_strict()


def test_amip_main_requires_explicit_initial_state(monkeypatch, tmp_path, capsys):
    """The real entrypoint refuses omission before setup; CLI/YAML choose IC.

    Intentional smoke starts remain available, including restart setup. This
    test must fail with the production unset sentinel or refusal removed.
    """
    from scripts.run import run_amip

    selected = []

    def stop_before_setup(args, parser, argv):
        selected.append((args.ic, args.ic_path))
        raise RuntimeError("IC selected before setup")

    monkeypatch.setattr(run_amip, "_resolve_land_model", stop_before_setup)
    empty = tmp_path / "empty.yaml"
    empty.write_text("dataset: analytical\n")
    null_ic = tmp_path / "null.yaml"
    null_ic.write_text("ic: null\n")
    # Neither temperature/humidity tweaks, a path alone, nor a checkpoint
    # chooses the IC that setup seeds before checkpoint restoration.
    for implicit in ([], ["--t-init", "290"], ["--rh-init", "0.5"],
                     ["--ic-path", "era5.zarr"],
                     ["--restart-from", "checkpoint.npz"],
                     ["--config", str(empty)], ["--config", str(null_ic)]):
        with pytest.raises(SystemExit) as exc:
            run_amip.main(implicit)
        assert exc.value.code == 2
        assert "requires an explicit initial-state selection" in capsys.readouterr().err
        assert not selected

    # main(None) is the shell path, not an empty argv supplied by a caller.
    monkeypatch.setattr(sys, "argv", ["run_amip.py", "--dataset", "analytical"])
    with pytest.raises(SystemExit) as exc:
        run_amip.main()
    assert exc.value.code == 2
    assert "requires an explicit initial-state selection" in capsys.readouterr().err
    assert not selected

    base = tmp_path / "base.yaml"
    base.write_text("ic: standard\n")
    deck = tmp_path / "deck.yaml"
    deck.write_text("include: base.yaml\n")
    production = _repo_root() / "config" / "amip" / "amip_production.yaml"
    for explicit, want in (
        (["--ic", "default"], ("default", "")),
        (["--ic=standard"], ("standard", "")),
        (["--ic", "era5", "--ic-path", "era5.zarr"], ("era5", "era5.zarr")),
        (["--restart-from", "checkpoint.npz", "--ic", "default"], ("default", "")),
        (["--config", str(deck)], ("standard", "")),
        (["--config", str(production)], ("era5", "")),
        (["--config", str(deck), "--ic", "default"], ("default", "")),
    ):
        with pytest.raises(RuntimeError, match="IC selected before setup"):
            run_amip.main(explicit)
        assert selected.pop() == want


def test_icon_vdiff_turbulence_cli_roundtrip():
    from legoesm.driver.physics_pipeline import turbulence_config_for

    parser = build_arg_parser()
    args = parser.parse_args(["--grid-type", "voronoi", "--turbulence", "icon_vdiff"])
    config = build_config_from_args(_postprocess_args(args, parser))
    config.validate_strict()
    assert config.turbulence == turbulence_config_for(config).scheme == "icon_vdiff"
    deck = _repo_root() / "config/amip/amip_icon_vdiff.yaml"
    assert _resolved_deck_fields(deck)["turbulence"] == "icon_vdiff"


def test_icon_tmx_cli_and_deck():
    from legoesm.atmosphere.physics.turbulence.icon_tmx import ICON_TMX_HARD_LIMIT, IconTmxConfig
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.driver.run_config_yaml import load_yaml_config

    deck = _repo_root() / "config/icon_port/icon_nh_tmx.yaml"
    for extra, kernel in (([], IconTmxConfig()),
                          (["--icon-tmx-exact"], IconTmxConfig(icon_exact=True, **ICON_TMX_HARD_LIMIT))):
        parser = build_arg_parser()
        parser.set_defaults(**load_yaml_config(str(deck), parser))
        config = build_config_from_args(_postprocess_args(
            parser.parse_args(["--dataset", "analytical", *extra]), parser))
        config.validate_strict()
        d = config.dycore
        assert (d.model_type, d.discretization, d.column_lane) == ("nonhydrostatic", "icon", True)
        assert config.turbulence == "icon_tmx" and config.icon_tmx_exact is bool(extra)
        tc = turbulence_config_for(config)
        assert (tc.icon_tmx.kernel if tc.icon_tmx else IconTmxConfig()) == kernel
    parser = build_arg_parser()
    for bad in ([], ["--column-lane", "--grid-type", "latlon"]):
        with pytest.raises(SystemExit):
            _postprocess_args(parser.parse_args(["--discretization", "icon", *bad]), parser)
    with pytest.raises(ValueError, match="icon_tmx_exact"):
        config._replace(turbulence="none").validate_strict()


def test_ozone_chem_variant_round_trips():
    from legoesm.driver.config import ExperimentConfig
    parser = build_arg_parser()
    for variant in ("ifs", "icon"):
        cfg = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--ifs-ozone-chem", "--ozone-chem-variant", variant,
        ]), parser))
        assert cfg.ozone_chem_variant == variant
        parsed = ExperimentConfig.from_amip_config(cfg.to_amip_config())
        assert parsed.ozone_chem_variant == variant and parsed.ifs_ozone_chem
