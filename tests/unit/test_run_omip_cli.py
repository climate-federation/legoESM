"""CLI coverage for the real OMIP entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from scripts.run.run_omip import (
    _create_setup,
    _init_rest_state,
    apply_run_precision,
    build_config_from_args,
    check_shortwave_options,
    parse_args,
)


def test_issue484_new_omip_flags_flow_to_config():
    args = parse_args([
        "--grid", "latlon",
        "--max-wallclock-seconds", "3600",
        "--restart-buffer-seconds", "300",
        "--seed", "77",
        "--vertical-mixing-scheme", "tke",
        "--kpp-ri-crit", "0.35",
        "--kpp-k-max", "1.2",
        "--kpp-k-conv", "1.4",
        "--kpp-k-bg", "2e-5",
        "--kpp-a-bg", "2e-4",
    ])
    cfg = build_config_from_args(args)

    assert cfg.max_wallclock_seconds == 3600
    assert cfg.restart_buffer_seconds == 300
    assert cfg.seed == 77
    assert cfg.vertical_mixing.scheme == "tke"
    assert cfg.vertical_mixing.kpp.Ri_crit == 0.35
    assert cfg.vertical_mixing.kpp.K_max == 1.2
    assert cfg.vertical_mixing.kpp.K_conv == 1.4
    assert cfg.vertical_mixing.kpp.K_bg == 2e-5
    assert cfg.vertical_mixing.kpp.A_bg == 2e-4


def test_kpp_smooth_switch_flags_flow_to_config():
    """The KPP smoothing widths default to the hard switches and round-trip."""
    off = build_config_from_args(parse_args(["--grid", "latlon"])).vertical_mixing.kpp
    names = ("conv_n2_width", "bl_edge_width", "nonlocal_gate_width", "stability_branch_width",
             "zeta_join_width", "n2_floor_width", "crossing_weight_floor")
    assert all(getattr(off, n) == 0.0 for n in names)
    assert off.crossing_linear_interp is False and off.crossing_sharpness == 20.0
    vals = (1e-6, 0.1, 1e-8, 2e-8, 0.05, 1e-8, 0.01)
    argv = ["--grid", "latlon", "--kpp-crossing-linear-interp", "--kpp-crossing-sharpness", "5"]
    for n, v in zip(names, vals):
        argv += ["--kpp-" + n.replace("_", "-"), str(v)]
    on = build_config_from_args(parse_args(argv)).vertical_mixing.kpp
    assert tuple(getattr(on, n) for n in names) == vals
    assert on.crossing_linear_interp is True and on.crossing_sharpness == 5.0


def test_A_h_scale_placement_flag_reaches_the_model_config():
    """Default: the latitude factors multiply the finished Laplacian, as before the flag."""
    from scripts.run.run_omip import _create_setup
    assert parse_args([]).A_h_scale_placement == "outside"
    assert parse_args(["--A-h-scale-placement", "inside"]).A_h_scale_placement == "inside"
    for kw, want in (({}, "outside"), ({"A_h_scale_placement": "inside"}, "inside")):
        cfg = _create_setup("latlon", "18x36", 4, 5000.0, physics_preset="full", water_type="II",
                            use_bathymetry=True, **kw)[2]
        assert cfg.lateral_viscosity.A_h_scale_placement == want


def test_kpp_bld_structure_flag_flows_to_config():
    """--kpp-bld-structure selects KPPConfig.bld_structure (default legacy)."""
    off = build_config_from_args(parse_args(["--grid", "latlon"]))
    assert off.vertical_mixing.kpp.bld_structure == "legacy"
    on = build_config_from_args(parse_args(
        ["--grid", "latlon", "--kpp-bld-structure", "cvmix", "--kpp-vt2-velocity-scale", "candidate"]))
    assert (on.vertical_mixing.kpp.bld_structure, on.vertical_mixing.kpp.vt2_velocity_scale) == (
        "cvmix", "candidate")
    assert build_config_from_args(parse_args(
        ["--grid", "latlon", "--kpp-bld-structure", "cvmix"])).vertical_mixing.kpp.bld_structure == "cvmix"
    with pytest.raises(ValueError, match="requires --kpp-vt2-velocity-scale candidate"):
        build_config_from_args(parse_args(
            ["--grid", "latlon", "--kpp-bld-structure", "cvmix", "--kpp-vt2-velocity-scale", "column"]))
    with pytest.raises(SystemExit):
        parse_args(["--grid", "latlon", "--kpp-bld-structure", "cvmx"])


def test_kpp_cvmix_option_flags_flow_to_config():
    """The KPP options reach KPPConfig; absent flags keep the defaults (candidate
    V_t^2 scale and the Monin-Obukhov limit on); the old forms stay selectable."""
    cfg = build_config_from_args(parse_args([
        "--grid", "latlon", "--kpp-vt2-velocity-scale", "candidate",
        "--kpp-actual-buoyancy-flux", "--kpp-gradient-surrogates"]))
    kpp = cfg.vertical_mixing.kpp
    assert (kpp.vt2_velocity_scale, kpp.actual_buoyancy_flux, kpp.gradient_surrogates) == (
        "candidate", True, True)
    kpp = build_config_from_args(parse_args(["--grid", "latlon"])).vertical_mixing.kpp
    assert (kpp.vt2_velocity_scale, kpp.actual_buoyancy_flux, kpp.gradient_surrogates,
            kpp.monin_obukhov_limit) == ("candidate", True, False, True)
    kpp = build_config_from_args(parse_args([
        "--grid", "latlon", "--kpp-vt2-velocity-scale", "column",
        "--no-kpp-monin-obukhov-limit"])).vertical_mixing.kpp
    assert (kpp.vt2_velocity_scale, kpp.monin_obukhov_limit) == ("column", False)
    kpp = build_config_from_args(parse_args(
        ["--grid", "latlon", "--no-kpp-actual-buoyancy-flux"])).vertical_mixing.kpp
    assert kpp.actual_buoyancy_flux is False


def test_shortwave_ohlmann_and_skin_fraction_flags_parse():
    args = parse_args(["--grid", "tripole", "--sw-penetration", "ohlmann_2003"])
    assert args.sw_penetration == "ohlmann_2003"
    args = parse_args(["--grid", "tripole", "--sw-penetration", "jerlov_2band",
                       "--sw-skin-fraction", "0"])
    assert args.sw_skin_fraction == 0.0
    assert parse_args(["--grid", "latlon"]).sw_skin_fraction is None


def test_langmuir_flag_flows_to_config():
    """--langmuir toggles KPPConfig.enable_langmuir (default off)."""
    off = build_config_from_args(parse_args(["--grid", "latlon"]))
    assert off.vertical_mixing.kpp.enable_langmuir is False
    on = build_config_from_args(parse_args([
        "--grid", "latlon", "--langmuir",
        "--langmuir-coeff", "0.12", "--langmuir-number-default", "0.25",
    ]))
    assert on.vertical_mixing.kpp.enable_langmuir is True
    assert on.vertical_mixing.kpp.langmuir_coeff == 0.12
    assert on.vertical_mixing.kpp.langmuir_number_default == 0.25


def test_default_nlev_is_40_for_climate_fidelity():
    """The default ocean vertical resolution is L40 (climate-usable minimum;
    SOTA OMIP models use ~60-75).  Pass --nlev to override."""
    assert parse_args(["--grid", "latlon"]).nlev == 40
    assert parse_args(["--grid", "latlon", "--nlev", "20"]).nlev == 20


def test_enable_latlon_spmd_flags_round_trip():
    """--enable-latlon-spmd / --spmd-n-devices parse and reach OMIPRunConfig
    (the lat-band SPMD restoring lane, part 2a of the ocean-SPMD promotion)."""
    args = parse_args(["--grid", "latlon"])
    assert args.enable_latlon_spmd is False
    assert args.spmd_n_devices == 0
    cfg = build_config_from_args(args)
    assert cfg.enable_latlon_spmd is False
    assert cfg.spmd_n_devices == 0

    args = parse_args(["--grid", "latlon", "--enable-latlon-spmd",
                       "--spmd-n-devices", "4"])
    cfg = build_config_from_args(args)
    assert cfg.enable_latlon_spmd is True
    assert cfg.spmd_n_devices == 4


def test_enable_mpas_spmd_flags_round_trip():
    """--enable-mpas-spmd parses and reaches OMIPRunConfig (the Voronoi SPMD
    ocean lane); it shares --spmd-n-devices / --multicontroller with the
    lat-band lane."""
    args = parse_args(["--grid", "mpas"])
    assert args.enable_mpas_spmd is False
    cfg = build_config_from_args(args)
    assert cfg.enable_mpas_spmd is False

    args = parse_args(["--grid", "mpas", "--enable-mpas-spmd",
                       "--spmd-n-devices", "8"])
    cfg = build_config_from_args(args)
    assert cfg.enable_mpas_spmd is True
    assert cfg.enable_latlon_spmd is False
    assert cfg.spmd_n_devices == 8


def test_mpas_lloyd_flag_round_trip():
    """--mpas-lloyd defaults to the production SCVT (50) and parses."""
    assert parse_args(["--grid", "mpas"]).mpas_lloyd == 50
    assert parse_args(["--grid", "mpas", "--mpas-lloyd", "0"]).mpas_lloyd == 0


def test_no_final_snapshot_flag_round_trip():
    """--no-final-snapshot is off by default; probe arms select it."""
    assert parse_args(["--grid", "mpas"]).no_final_snapshot is False
    assert parse_args(["--grid", "tripole", "--no-final-snapshot"]).no_final_snapshot is True


def test_multicontroller_flags_round_trip():
    """--multicontroller / --coordinator parse and reach OMIPRunConfig
    (the route-B cross-process lane, part 2c of the ocean-SPMD promotion)."""
    args = parse_args(["--grid", "latlon"])
    assert args.multicontroller is False
    assert args.coordinator is None
    cfg = build_config_from_args(args)
    assert cfg.multicontroller is False
    assert cfg.coordinator is None

    args = parse_args([
        "--grid", "latlon", "--enable-latlon-spmd", "--multicontroller",
        "--coordinator", "localhost:12345"])
    cfg = build_config_from_args(args)
    assert cfg.multicontroller is True
    assert cfg.coordinator == "localhost:12345"


def test_multicontroller_without_spmd_refused():
    """--multicontroller alone (no --enable-latlon-spmd) must hard-fail BEFORE
    any device work: otherwise every rank runs the full serial model and
    clobbers the same output paths (codex r2 #2).  The guard sits right after
    build_config_from_args, so this raises without building a model."""
    from scripts.run.run_omip import run_omip_single

    args = parse_args(["--grid", "latlon", "--multicontroller"])
    assert args.enable_latlon_spmd is False
    with pytest.raises(SystemExit, match="requires --enable-latlon-spmd"):
        run_omip_single("latlon", args)


def test_mpas_k_zeta_bih_pin_round_trips():
    """--mpas-k-zeta-bih pins the biharmonic vorticity damping; absent = derived
    from the mesh spacing (None reaches _create_setup, which leaves the model to
    scale it)."""
    assert parse_args(["--grid", "mpas"]).mpas_k_zeta_bih is None
    assert parse_args(["--grid", "mpas", "--mpas-k-zeta-bih", "1e14"]
                      ).mpas_k_zeta_bih == 1.0e14
    assert parse_args(["--grid", "mpas", "--mpas-k-zeta-bih", "0"]
                      ).mpas_k_zeta_bih == 0.0


def test_jra55_sea_ice_flag_parses():
    """--jra55-sea-ice opt-in (default off) drives the prognostic slab ice
    wired into the JRA55 scan block loop."""
    assert parse_args(["--grid", "latlon"]).jra55_sea_ice is False
    assert parse_args(["--grid", "latlon", "--jra55-sea-ice"]).jra55_sea_ice is True


def test_surface_stability_scheme_flag_round_trip():
    """--surface-stability-scheme parses, defaults byte-identically to
    dyer1974, and rejects unknown names (dispatch hardening at argparse)."""
    assert (parse_args(["--grid", "latlon"]).surface_stability_scheme
            == "dyer1974")
    assert (parse_args(["--grid", "latlon", "--surface-stability-scheme",
                        "grachev2007_sheba"]).surface_stability_scheme
            == "grachev2007_sheba")
    with pytest.raises(SystemExit):
        parse_args(["--grid", "latlon",
                    "--surface-stability-scheme", "dyer1975"])


def test_precision_default_is_fp64_backward_compatible():
    """OMIP ran unconditional fp64 before the flag; the default MUST stay
    fp64 so existing runs are numerically unchanged."""
    cfg = build_config_from_args(parse_args(["--grid", "latlon"]))
    assert cfg.precision == "fp64"


def test_precision_flag_flows_to_config():
    for mode in ("fp32", "fp64", "mixed"):
        cfg = build_config_from_args(
            parse_args(["--grid", "latlon", "--precision", mode]))
        assert cfg.precision == mode


def test_precision_unknown_mode_rejected():
    """Argparse choices reject an unknown precision (no silent default)."""
    with pytest.raises(SystemExit):
        parse_args(["--grid", "latlon", "--precision", "bf16"])


def test_apply_run_precision_applies_global_policy():
    """run_omip_single() applies precision even when called directly (not via
    main): the unconditional module-import set_policy(fp64) was removed, so a
    direct in-process caller must not silently inherit a stale/default policy
    (codex 2026-06-21). apply_run_precision is the shared idempotent entry."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from legoesm.core.precision import (
        PrecisionPolicy, set_policy, resolve_dtype, clear_module_overrides)
    from scripts.run.run_omip import apply_run_precision

    try:
        # Simulate a stale/wrong active policy (what a long-lived process or a
        # prior import could leave behind).
        clear_module_overrides()
        set_policy(PrecisionPolicy.fp32())
        assert resolve_dtype("tracer_advection", "compute") == jnp.dtype("float32")
        apply_run_precision(
            parse_args(["--grid", "latlon", "--precision", "fp64"]))
        assert resolve_dtype("tracer_advection", "compute") == jnp.dtype("float64")
    finally:
        clear_module_overrides()
        set_policy(PrecisionPolicy.fp64())


@pytest.fixture
def precision_state():
    """Restore x64, the global policy and the module overrides."""
    import jax
    from legoesm.core.precision import (
        clear_module_overrides, get_policy, set_policy)

    x64, policy = jax.config.jax_enable_x64, get_policy()
    yield
    jax.config.update("jax_enable_x64", x64)
    clear_module_overrides()
    set_policy(policy)


def test_fp32_run_sums_fixer_budgets_in_fp64(precision_state):
    """#2985: only the fixer's budget sums widen; state and kernels stay fp32,
    and the other modes get no extra override."""
    import jax
    import jax.numpy as jnp
    from legoesm.core.precision import get_module_overrides, resolve_dtype
    from scripts.run.run_omip import apply_run_precision

    jax.config.update("jax_enable_x64", True)
    apply_run_precision(parse_args(["--grid", "latlon", "--precision", "fp32"]))
    assert resolve_dtype("ocean_diagnostics", "accumulate") == jnp.float64
    assert list(get_module_overrides()) == ["ocean_diagnostics"]
    for role in ("storage", "compute", "accumulate", "control"):
        assert resolve_dtype(None, role) == jnp.float32

    apply_run_precision(parse_args(
        ["--grid", "latlon", "--precision", "fp32", "--no-conservation-fixer"]))
    assert get_module_overrides() == {}
    apply_run_precision(parse_args(["--grid", "latlon"]))
    assert get_module_overrides() == {}


def test_fp32_run_with_fixer_refuses_without_x64(precision_state):
    """The resolver turns fp64 into fp32 when x64 is off; the run must stop and
    say what to do, not leak."""
    import jax
    from scripts.run.run_omip import apply_run_precision

    jax.config.update("jax_enable_x64", False)
    with pytest.raises(SystemExit) as err:
        apply_run_precision(parse_args(["--grid", "latlon", "--precision", "fp32"]))
    for remedy in ("JAX_ENABLE_X64=1", "--precision", "--no-conservation-fixer"):
        assert remedy in str(err.value)
    apply_run_precision(parse_args(
        ["--grid", "latlon", "--precision", "fp32", "--no-conservation-fixer"]))


# --- issue #691: --config / --require-config -------------------------------

def _omip_example_config():
    from pathlib import Path
    return (Path(__file__).resolve().parents[2]
            / "config" / "omip" / "omip_example.yaml")


def test_config_yaml_round_trips_to_args():
    """The committed example config loads and every key reaches args (a key
    that were not a valid dest would raise in load_yaml_config)."""
    args = parse_args(["--config", str(_omip_example_config())])
    assert args.grid == "latlon"
    assert args.nlev == 40
    assert args.dt == 3600.0
    assert args.vertical_mixing_scheme == "kpp"
    assert args.kpp_ri_crit == 0.3
    cfg = build_config_from_args(args)
    assert cfg.vertical_mixing.scheme == "kpp"
    assert cfg.vertical_mixing.kpp.Ri_crit == 0.3


def test_config_yaml_explicit_cli_flag_overrides_file():
    """Precedence: an explicit CLI flag beats the config file value."""
    args = parse_args(["--config", str(_omip_example_config()), "--nlev", "20"])
    assert args.nlev == 20


def test_config_unknown_key_raises():
    """A config key that is not a valid argument dest is a hard error."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("not_a_real_dest: 5\n")
        bad = f.name
    with pytest.raises(SystemExit):
        parse_args(["--config", bad])


def test_config_invalid_choice_raises():
    """A scheme literal supplied via --config is choices-validated at load
    (set_defaults bypasses argparse's own choices check) — dispatch-hardening."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("vertical_mixing_scheme: garbage\n")
        bad = f.name
    with pytest.raises(SystemExit):
        parse_args(["--config", bad])


def test_require_config_without_config_errors():
    with pytest.raises(SystemExit):
        parse_args(["--require-config", "--grid", "latlon"])


def test_require_config_with_config_ok():
    args = parse_args(["--require-config", "--config", str(_omip_example_config())])
    assert args.config is not None


def test_params_flag_parses():
    assert parse_args(["--grid", "latlon", "--params", "x.yaml"]).params == "x.yaml"


def test_params_routes_kpp_override_into_config():
    """A calibration --params entry routes into the built OMIPRunConfig's nested
    KPPConfig (the whole point of the qualified-name loader, #691)."""
    from legoesm.driver.run_config_yaml import apply_params_to_config
    from legoesm.training.param_collector import build_registry
    m = next(m for m in build_registry() if m.config_class == "KPPConfig")
    lo, hi = m.bounds
    val = (lo + hi) / 2.0
    cfg = build_config_from_args(parse_args(["--grid", "latlon"]))
    out = apply_params_to_config(cfg, {m.qualified_name: val}, driver="run_omip")
    assert getattr(out.vertical_mixing.kpp, m.field) == val


def test_params_routes_treguier_aei0_into_config():
    """#724: the Treguier-1997 adaptive-GM cap (ocean.lat.treguier.aei0) routes
    into the built OMIPRunConfig's nested GMRediConfig.treguier — the config
    _create_setup threads into the realistic-bathymetry lat-lon path."""
    from legoesm.driver.run_config_yaml import apply_params_to_config
    cfg = build_config_from_args(parse_args(["--grid", "latlon"]))
    out = apply_params_to_config(
        cfg, {"ocean.lat.treguier.aei0": 1800.0}, driver="run_omip")
    assert out.gm_redi.treguier.aei0 == 1800.0
    # Sibling GM/Redi + Visbeck tunables ride the same nested config.
    out2 = apply_params_to_config(
        cfg,
        {"ocean.lat.gm_redi.kappa_GM": 900.0,
         "ocean.lat.visbeck.alpha": 0.02},
        driver="run_omip")
    assert out2.gm_redi.kappa_GM == 900.0
    assert out2.gm_redi.visbeck.alpha == 0.02


def test_gm_redi_default_matches_production_bathy_values():
    """Hoisting bathy_gm_redi out of _create_setup must not change the
    production ETOPO-bathymetry defaults (byte-identical run)."""
    cfg = build_config_from_args(parse_args(["--grid", "latlon"]))
    assert cfg.gm_redi.kappa_GM == 800.0
    assert cfg.gm_redi.kappa_Redi == 800.0
    assert cfg.gm_redi.S_max == 0.005
    assert cfg.gm_redi.visbeck.enabled is True
    assert cfg.gm_redi.visbeck.alpha == 0.015
    assert cfg.gm_redi.visbeck.kappa_min == 200.0
    assert cfg.gm_redi.visbeck.kappa_max == 2000.0
    # Treguier stays at its disabled default (mutually exclusive with visbeck).
    assert cfg.gm_redi.treguier.enabled is False


def test_example_params_file_loads_and_applies():
    """The committed config/omip/params_example.yaml is a valid calibration
    file (every key in the registry, in bounds, routable)."""
    from legoesm.driver.run_config_yaml import (
        apply_params_to_config,
        load_params_config,
    )
    p = _omip_example_config().parent / "params_example.yaml"
    cfg = build_config_from_args(parse_args(["--grid", "latlon"]))
    out = apply_params_to_config(cfg, load_params_config(str(p)), driver="run_omip")
    assert out.vertical_mixing.kpp.K_bg == 1.0e-5


def test_iwm_flags_flow_to_config():
    """--iwm* flags round-trip into VerticalMixingConfig.iwm (zdfiwm)."""
    off = build_config_from_args(parse_args(["--grid", "latlon"]))
    assert off.vertical_mixing.iwm.enabled is False
    assert off.vertical_mixing.iwm.mevar is False
    assert off.vertical_mixing.iwm.tsdiff is False

    on = build_config_from_args(parse_args([
        "--grid", "latlon",
        "--iwm", "--iwm-mevar",
        "--iwm-power-bot", "2e-4",
        "--iwm-power-cri", "3e-4",
        "--iwm-power-nsq", "4e-4",
        "--iwm-power-sho", "5e-4",
        "--iwm-scale-bot", "250.0",
        "--iwm-scale-cri", "125.0",
    ]))
    iwm = on.vertical_mixing.iwm
    assert iwm.enabled is True
    assert iwm.mevar is True
    assert iwm.tsdiff is False
    assert iwm.power_bot_wm2 == 2e-4
    assert iwm.power_cri_wm2 == 3e-4
    assert iwm.power_nsq_wm2 == 4e-4
    assert iwm.power_sho_wm2 == 5e-4
    assert iwm.scale_bot_m == 250.0
    assert iwm.scale_cri_m == 125.0


def test_bottom_drag_scheme_flags_parse():
    """--bottom-drag-scheme + NEMO zdfdrg parameter flags parse; the ORACLE
    (ORCA1 namdrg_bot) values are the flag defaults."""
    args = parse_args(["--grid", "latlon"])
    assert args.bottom_drag_scheme == "legacy"
    assert args.bottom_drag_cd0 == 1.0e-3
    assert args.bottom_drag_cdmax == 0.1
    assert args.bottom_drag_z0 == 3.0e-3
    assert args.bottom_drag_ke0 == 2.5e-3

    args = parse_args([
        "--grid", "latlon",
        "--bottom-drag-scheme", "nemo_loglayer",
        "--bottom-drag-cd0", "2e-3",
        "--bottom-drag-ke0", "1e-3",
    ])
    assert args.bottom_drag_scheme == "nemo_loglayer"
    assert args.bottom_drag_cd0 == 2e-3
    assert args.bottom_drag_ke0 == 1e-3

    with pytest.raises(SystemExit):
        parse_args(["--grid", "latlon",
                    "--bottom-drag-scheme", "nemo_typo"])


def test_iwm_override_installs_physics_on_flat_latlon():
    """codex r2 #1: --iwm on the flat-bottom lat-lon path (config.physics is
    None) must NOT silently no-op — the override helper installs a minimal
    physics pipeline carrying the IWM rider, forces the implicit vertical
    solve, and forces the NEMO zdfiwm_init molecular backgrounds."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm import constants
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from scripts.run.run_omip import _apply_drag_iwm_overrides

    args = parse_args(["--grid", "latlon", "--iwm"])
    grid = create_latlon_grid(n_lat=6, n_lon=8)
    z = create_ocean_z_star(n_levels=4, H_max=2000.0)
    config = LatLonCGridOceanConfig.from_flat()   # physics=None (flat path)
    model = LatLonCGridOceanModel(grid, z, config)
    config2, model2 = _apply_drag_iwm_overrides(
        args, "latlon", grid, z, config, model)
    assert config2.physics is not None
    assert config2.physics.vertical_mixing.iwm.enabled is True
    assert config2.implicit_vertical_mixing is True
    assert config2.A_v == constants.nu_ocean_molecular
    assert config2.K_v == 1.0e-10
    assert model2._iwm_forcing is None            # uniform fallback mode


def test_barotropic_wide_halo_flags_round_trip():
    """--barotropic-wide-halo(-chunk) reach the nested BarotropicConfig via
    the flat-name mapping and the drag/iwm override hook; default is OFF
    (bit-identical config)."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from scripts.run.run_omip import _apply_drag_iwm_overrides

    off = parse_args(["--grid", "latlon"])
    assert off.barotropic_wide_halo is False
    assert off.barotropic_wide_halo_chunk == 0

    args = parse_args(["--grid", "latlon", "--barotropic-wide-halo",
                       "--barotropic-wide-halo-chunk", "4"])
    assert args.barotropic_wide_halo is True
    assert args.barotropic_wide_halo_chunk == 4

    grid = create_latlon_grid(n_lat=6, n_lon=8)
    z = create_ocean_z_star(n_levels=4, H_max=2000.0)
    config = LatLonCGridOceanConfig.from_flat()
    model = LatLonCGridOceanModel(grid, z, config)
    config2, _model2 = _apply_drag_iwm_overrides(
        args, "latlon", grid, z, config, model)
    assert config2.barotropic.barotropic_wide_halo is True
    assert config2.barotropic.barotropic_wide_halo_chunk == 4
    # The flag also sets the (validator-required) explicit local clamp.
    assert config2.barotropic.barotropic_local_subcycle_clamp is True
    # No-flag path leaves the config object bit-identical.
    config3, _ = _apply_drag_iwm_overrides(off, "latlon", grid, z,
                                           config, model)
    assert config3.barotropic.barotropic_wide_halo is False


def test_barotropic_wide_halo_refused_off_latlon():
    """Non-latlon grids must refuse the flag loudly, not silently ignore."""
    import pytest as _pytest

    from scripts.run.run_omip import _apply_drag_iwm_overrides

    args = parse_args(["--grid", "cubed_sphere", "--barotropic-wide-halo"])

    class _StubCfg:  # cube ocean config: no flat barotropic fields
        bottom_drag_scheme = "legacy"

    with _pytest.raises(SystemExit, match="wide-halo"):
        _apply_drag_iwm_overrides(
            args, "cubed_sphere", None, None, _StubCfg(), object())


# ===========================================================================
# Double-diffusive mixing (zdfddm) reachability
# ===========================================================================

def test_ddm_flag_flows_to_config():
    """--ddm round-trips into VerticalMixingConfig.ddm.

    Before this flag existed, DDM was UNREACHABLE: it is implemented and
    oracle-pinned (PR #1074), defaults OFF, and its only gate --
    ``DoubleDiffusionConfig.enabled`` -- is a BOOL. Only ``:float`` fields are
    ``__param_spec__``-eligible, so ``--params`` can set ddm's rn_avts/rn_hsbfr
    but can NEVER set the switch that makes them do anything.

    NOTE this asserts the HELPER only. That is not sufficient on its own --
    see test_ddm_reaches_the_model_on_the_flat_latlon_path, which is the load-
    bearing one.
    """
    off = build_config_from_args(parse_args(["--grid", "latlon"]))
    assert off.vertical_mixing.ddm.enabled is False, "default must stay OFF"

    on = build_config_from_args(parse_args(["--grid", "latlon", "--ddm"]))
    assert on.vertical_mixing.ddm.enabled is True


def test_ddm_reaches_the_model_on_the_flat_latlon_path():
    """THE load-bearing pin: --ddm must reach config.physics in PRODUCTION.

    The first version of the --ddm tests asserted only that
    build_vertical_mixing_config_from_args returned ddm.enabled=True -- helper
    wiring, not reachability. The flag was still INERT on the default flat
    lat-lon path, because run_omip ships config.physics=None there and
    _apply_drag_iwm_overrides returned early unless drag or --iwm was set. So
    the tests were green and the scheme was still unselectable: the exact bug
    this branch exists to remove, re-created by its own fix (codex).

    The identical trap is already recorded in that function for --iwm ("codex
    r2 #1"). It was fixed for --iwm only; --ddm was added later and fell in.
    """
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from scripts.run.run_omip import _apply_drag_iwm_overrides

    args = parse_args(["--grid", "latlon", "--ddm"])
    grid = create_latlon_grid(n_lat=6, n_lon=8)
    z = create_ocean_z_star(n_levels=4, H_max=2000.0)
    config = LatLonCGridOceanConfig.from_flat()   # physics=None (flat path)
    model = LatLonCGridOceanModel(grid, z, config)
    config2, _ = _apply_drag_iwm_overrides(args, "latlon", grid, z, config, model)

    assert config2.physics is not None, "--ddm never reached config.physics"
    assert config2.physics.vertical_mixing.ddm.enabled is True
    # DDM contributes only through the implicit solve and RAISES on an explicit
    # path, so the flag must force it rather than die on an invisible guard.
    assert config2.implicit_vertical_mixing is True


def test_bare_ddm_does_not_steal_the_zdfiwm_molecular_backgrounds():
    """The molecular-background override is a zdfiwm_init convention (the wave
    field IS the interior background), not a property of additive mixing. A
    bare --ddm must NOT silently strip the user's A_v/K_v."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm import constants
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from scripts.run.run_omip import _apply_drag_iwm_overrides

    args = parse_args(["--grid", "latlon", "--ddm"])
    grid = create_latlon_grid(n_lat=6, n_lon=8)
    z = create_ocean_z_star(n_levels=4, H_max=2000.0)
    # Pin explicit, non-molecular backgrounds so "unchanged" is observable --
    # an earlier version of this test compared against whatever the default
    # happened to be and was tautological (codex).
    config = LatLonCGridOceanConfig.from_flat(A_v=3.0e-4, K_v=7.0e-5)
    model = LatLonCGridOceanModel(grid, z, config)
    config2, _ = _apply_drag_iwm_overrides(args, "latlon", grid, z, config, model)
    assert config2.physics.vertical_mixing.ddm.enabled is True   # ddm DID apply
    assert config2.A_v == 3.0e-4, "bare --ddm stole the user's A_v"
    assert config2.K_v == 7.0e-5, "bare --ddm stole the user's K_v"
    assert config2.A_v != constants.nu_ocean_molecular

    # ... and --iwm DOES take them (the zdfiwm_init convention), so the gating
    # is real rather than vacuous.
    cfg_i = LatLonCGridOceanConfig.from_flat(A_v=3.0e-4, K_v=7.0e-5)
    cfg_i2, _ = _apply_drag_iwm_overrides(
        parse_args(["--grid", "latlon", "--iwm"]), "latlon", grid, z, cfg_i,
        LatLonCGridOceanModel(grid, z, cfg_i))
    assert cfg_i2.A_v == constants.nu_ocean_molecular
    assert cfg_i2.K_v == 1.0e-10


def test_ddm_float_knobs_stay_on_params_not_flags():
    """The float knobs are reachable via --params, per the repo convention that
    spec'd float tunables need no dedicated flag -- so this PR adds ONLY the
    bool gate. Pins that they really are reachable that way."""
    from legoesm.ocean.physics.vertical_mixing.double_diffusion import (
        __param_spec__ as ddm_spec,
    )
    params = ddm_spec["DoubleDiffusionConfig"]["params"]
    assert {"rn_avts", "rn_hsbfr"} <= set(params)
    assert ddm_spec["DoubleDiffusionConfig"]["scheme_key"] == "ocean.vm.ddm"
    # and `enabled` must NOT be spec'd (it is a bool -- not spec-eligible)
    assert "enabled" not in params


@pytest.mark.parametrize("scheme", [None, "catke", "kpp"])
@pytest.mark.parametrize("flag,attr", [("--iwm", "iwm"), ("--ddm", "ddm")])
def test_additive_mixing_flags_reach_every_scheme(scheme, flag, attr):
    """iwm/ddm are both ADDITIVE riders applied AFTER the primary closure (NEMO
    zdfphy ordering), so they are independent of which closure ran and must
    survive every --vertical-mixing-scheme.

    They land in different places: IWM adds onto the tracer AND momentum
    profiles inside compute_vertical_K_profiles, while DDM contributes
    heat/salt-only diffusivities (avm untouched) applied later in the lat-lon
    model's implicit salinity solve (codex corrected an earlier claim here).

    REGRESSION: the catke branch of build_vertical_mixing_config_from_args
    returned early WITHOUT passing iwm=, so `--iwm --vertical-mixing-scheme
    catke` parsed fine and then ran with internal-wave mixing silently OFF.
    Only the KPP-tuning flags are legitimately inapplicable to catke.
    """
    argv = ["--grid", "latlon", flag]
    if scheme is not None:
        argv += ["--vertical-mixing-scheme", scheme]
    vm = build_config_from_args(parse_args(argv)).vertical_mixing
    assert getattr(vm, attr).enabled is True, (
        f"{flag} was silently dropped for --vertical-mixing-scheme {scheme}"
    )


def test_ddm_forces_implicit_mixing_at_parse_time():
    """The force must happen in parse_args, not only in the later override hook.

    The bathymetry path builds its config+model from `args` BEFORE
    _apply_drag_iwm_overrides runs, so a force that lives only in that hook came
    too late: the LatLonCGridOceanModel constructor guard raised, and the user
    got an error they could not connect to the flag they passed (codex).
    """
    assert parse_args(["--ddm"]).implicit_vertical_mixing is True
    assert parse_args(["--iwm"]).implicit_vertical_mixing is True
    # and a run that asked for neither is untouched
    assert parse_args([]).implicit_vertical_mixing is False


@pytest.mark.parametrize("grid", ["cubed_sphere"])
def test_ddm_rejected_loudly_on_unsupported_grids(grid):
    """--ddm was silently INERT on cubed_sphere (setup ships physics=None and
    the non-latlon branch never wired it). A flag that parses and does nothing
    is the failure this branch removes -- reject it instead, mirroring the
    existing --iwm grid guard."""
    from scripts.run.run_omip import _apply_drag_iwm_overrides

    args = parse_args(["--grid", grid, "--ddm"])
    with pytest.raises(SystemExit, match="--ddm is supported on the lat-lon"):
        _apply_drag_iwm_overrides(args, grid, None, None, object(), object())


# ---------------------------------------------------------------------------
# --dz-ref-file: exact external vertical grid (FESOM CORE2 47 levels, NEMO
# e3t_1d).  Without it the level COUNT can be matched but not the PLACEMENT --
# `dz_ref_override` existed in `_create_setup` but was unreachable from the CLI.
# ---------------------------------------------------------------------------

def test_dz_ref_file_defaults_to_none():
    from scripts.run.run_omip import load_dz_ref_file

    assert parse_args(["--grid", "latlon"]).dz_ref_file is None
    assert load_dz_ref_file(None) is None


def test_dz_ref_file_round_trips_text_and_npy(tmp_path):
    import numpy as np

    from scripts.run.run_omip import load_dz_ref_file

    dz = np.array([5.0, 5.0, 10.0, 20.0, 40.0])

    txt = tmp_path / "levels.txt"
    txt.write_text("# FESOM CORE2-style thicknesses [m]\n"
                   + "\n".join(f"{v}" for v in dz) + "\n")
    args = parse_args(["--grid", "latlon", "--dz-ref-file", str(txt)])
    assert args.dz_ref_file == str(txt)
    np.testing.assert_allclose(load_dz_ref_file(str(txt)), dz)

    npy = tmp_path / "levels.npy"
    np.save(npy, dz)
    np.testing.assert_allclose(load_dz_ref_file(str(npy)), dz)


def test_dz_ref_file_builds_the_exact_z_star_coordinate(tmp_path):
    """The loaded thicknesses must become the model's ACTUAL layers, not a
    stretched approximation to them."""
    import numpy as np

    from legoesm.ocean.vertical import create_z_star_from_thicknesses
    from scripts.run.run_omip import load_dz_ref_file

    dz = np.array([5.0, 5.0, 10.0, 10.0, 10.0, 15.0, 20.0, 25.0])
    p = tmp_path / "levels.txt"
    p.write_text("\n".join(f"{v}" for v in dz))
    z_coord = create_z_star_from_thicknesses(load_dz_ref_file(str(p)))
    np.testing.assert_allclose(np.asarray(z_coord.dz_ref), dz, rtol=0, atol=0)
    # Interfaces are the cumulative sum, so the bottom is the total depth.
    assert float(np.abs(np.asarray(z_coord.z_half_ref)[-1])) == pytest.approx(
        float(dz.sum()))


def test_thickness_only_setup_explicitly_selects_legacy_e3w(monkeypatch):
    """The real override path cannot claim a raw mesh operand it does not own."""
    import numpy as np
    import legoesm.ocean.vertical as vertical
    from scripts.run import run_omip

    seen = {}

    class SetupReached(Exception):
        pass

    def capture(dz, t_depth_ref_m=None, **kwargs):
        seen["t_depth_ref_m"] = t_depth_ref_m
        seen.update(kwargs)
        raise SetupReached

    monkeypatch.setattr(vertical, "create_z_star_from_thicknesses", capture)
    with pytest.raises(SetupReached):
        run_omip._create_setup(
            "mpas", "ico1", 3, 60.0, "full", "type1",
            dz_ref_override=np.array([10.0, 20.0, 30.0]))
    assert seen == {"t_depth_ref_m": None, "nemo_e3w_source": "depth_difference"}


def test_viscosity_overrides_reach_the_plain_latlon_lane():
    """--A-h / --K-h used to be read only by the realistic-bathymetry branch,
    so on every other lane (the tripole NEMO-mesh lane included) they parsed
    and did nothing.  A 1/12 degree run needs a viscosity ~30x below the ~5
    degree default to satisfy the explicit stability limit, so an inert flag
    there is a silently unstable run."""
    import scripts.run.run_omip as run_omip

    _, _, cfg, _, _ = run_omip._create_setup(
        "latlon", "8x16", 3, 1000.0, "none", "type1",
        A_h_override=3.0e3, K_h_override=2.0e3)
    assert float(cfg.lateral_viscosity.A_h) == 3.0e3
    assert float(cfg.K_h) == 2.0e3

    _, _, cfg_default, _, _ = run_omip._create_setup(
        "latlon", "8x16", 3, 1000.0, "none", "type1")
    assert float(cfg_default.lateral_viscosity.A_h) == 1.0e5    # default untouched


def test_overrides_reach_the_tripole_recipe(monkeypatch, tmp_path):
    """The tripole lane does NOT build its configuration in the branch the
    other two tests cover: it calls the NEMO-match recipe, which the driver
    used to invoke with its physics argument only.  A probe arm that lowered
    the viscosity by a factor of 33 therefore reproduced the baseline to three
    digits -- the knob reached nothing.  Pin that the overrides now arrive as
    recipe fields, and that an un-overridden run still asks for the recipe
    default."""
    import scripts.run.run_omip as run_omip
    from legoesm.ocean.fidelity import nemo_match_recipe

    seen = {}
    real = nemo_match_recipe.nemo_match_tripole_model_config

    def capture(cfg=None, **kw):
        seen["cfg"] = cfg
        return real(cfg, **kw)

    monkeypatch.setattr(nemo_match_recipe,
                        "nemo_match_tripole_model_config", capture)
    # reuse the synthetic NEMO-like mesh the tripole grid tests write, so this
    # needs no data files
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grids"))
    from test_tripole_multifile_mesh import _write_tripole_like_mesh
    mesh = tmp_path / "mesh.nc"
    _write_tripole_like_mesh(mesh, 8, 12, dead_north_row=False)

    _, _, cfg, _, _ = run_omip._create_setup(
        "tripole", "eorca1", 3, 1000.0, "none", "type1",
        tripole_mesh=str(mesh), tripole_fold_convention="(n_lon-i)%n_lon",
        A_h_override=3.0e3, pgf_scheme="smc03")
    assert seen["cfg"] is not None
    assert seen["cfg"].A_h == 3.0e3
    assert seen["cfg"].pgf_scheme == "smc03"
    assert cfg.pgf_scheme == "smc03"
    assert float(cfg.lateral_viscosity.A_h) == 3.0e3

    seen.clear()
    run_omip._create_setup("tripole", "eorca1", 3, 1000.0, "none", "type1",
                           tripole_mesh=str(mesh),
                           tripole_fold_convention="(n_lon-i)%n_lon")
    assert seen["cfg"] is None          # recipe default, byte-identical


def test_pgf_scheme_override_reaches_the_plain_latlon_lane():
    """Same inert-flag defect as the viscosity overrides: the pressure-gradient
    scheme selector was read only by the realistic-bathymetry branch.  The
    tripole lane now carries partial cells, where the density-Jacobian scheme
    is the one built for the geometry, so the selector has to reach it."""
    import scripts.run.run_omip as run_omip

    _, _, cfg, _, _ = run_omip._create_setup(
        "latlon", "8x16", 3, 1000.0, "none", "type1", pgf_scheme="smc03")
    assert cfg.pgf_scheme == "smc03"

    _, _, cfg_default, _, _ = run_omip._create_setup(
        "latlon", "8x16", 3, 1000.0, "none", "type1")
    assert cfg_default.pgf_scheme == "adcroft"    # default untouched


@pytest.mark.parametrize("bad,match", [
    ("", "empty"),
    ("5.0\n-1.0\n", "non-positive"),
    ("5.0\nnan\n", "non-finite"),
])
def test_dz_ref_file_rejects_bad_profiles(tmp_path, bad, match):
    """A non-positive or non-finite thickness makes z* non-monotonic and every
    depth-indexed diagnostic downstream quietly wrong -- fail at parse time."""
    from scripts.run.run_omip import load_dz_ref_file

    p = tmp_path / "bad.txt"
    p.write_text(bad)
    with pytest.raises(SystemExit, match=match):
        load_dz_ref_file(str(p))


def test_dz_ref_file_missing_path_raises():
    from scripts.run.run_omip import load_dz_ref_file

    with pytest.raises(SystemExit, match="not found"):
        load_dz_ref_file("/nonexistent/levels.txt")


# ---------------------------------------------------------------------------
# Sea-ice rheology.  The --jra55-sea-ice lane used to hard-code
# SeaIceConfig(), i.e. dynamics="none" / n_categories=1 -- a thermodynamic slab
# with NO rheology, unreachable from the CLI, while FESOM2 runs EVP with 120
# subcycles.  These pin the new flags AND the unchanged default.
# ---------------------------------------------------------------------------

def test_ice_rheology_defaults_reproduce_the_historical_slab():
    args = parse_args(["--grid", "latlon"])
    assert args.ice_dynamics == "none"
    assert args.ice_categories == 1
    for f in ("ice_n_evp", "ice_p_star", "ice_e_yield", "ice_c_strength",
              "ice_delta_min", "ice_alpha_mevp", "ice_beta_mevp"):
        assert getattr(args, f) is None, f


def test_ice_rheology_flags_parse():
    args = parse_args([
        "--grid", "latlon",
        "--ice-dynamics", "evp",
        "--ice-categories", "7",
        "--ice-n-evp", "120",
        "--ice-p-star", "30000",
        "--ice-e-yield", "2.0",
        "--ice-c-strength", "20.0",
        "--ice-delta-min", "1e-11",
        "--ice-alpha-mevp", "250",
        "--ice-beta-mevp", "250",
    ])
    assert args.ice_dynamics == "evp"
    assert args.ice_categories == 7
    assert args.ice_n_evp == 120
    assert args.ice_p_star == 30000.0
    assert args.ice_delta_min == 1e-11
    assert args.ice_alpha_mevp == 250.0


def test_ice_dynamics_rejects_unknown_solver():
    with pytest.raises(SystemExit):
        parse_args(["--grid", "latlon", "--ice-dynamics", "vp"])


# ---------------------------------------------------------------------------
# River-runoff routing (--runoff-routing / --runoff-radius-km).
# Default "none" keeps the historical behaviour, in which runoff landing on a
# dry cell is DISCARDED by the model's masking (~71 % of the JRA55-do total).
# ---------------------------------------------------------------------------

def test_runoff_routing_defaults_to_the_historical_behaviour():
    args = parse_args(["--grid", "latlon"])
    assert args.runoff_routing == "none"
    assert args.runoff_radius_km == 500.0   # FESOM2 runoff_radius


def test_runoff_routing_flags_parse():
    args = parse_args(["--grid", "latlon", "--runoff-routing", "spread",
                       "--runoff-radius-km", "300"])
    assert args.runoff_routing == "spread"
    assert args.runoff_radius_km == 300.0


def test_runoff_routing_rejects_unknown_scheme():
    with pytest.raises(SystemExit):
        parse_args(["--grid", "latlon", "--runoff-routing", "nearset"])


def test_route_runoff_stack_is_identity_without_a_map():
    """`--runoff-routing none` must not touch a single value."""
    import numpy as np

    from scripts.run.run_omip import _route_runoff_stack

    stack = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    out = _route_runoff_stack(stack, None)
    assert out is stack


def test_route_runoff_stack_conserves_over_the_whole_stack():
    """Routing is applied per record; the discharge of EVERY record must
    survive, not just the first."""
    import numpy as np

    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.forcing.runoff_mapper import build_runoff_map
    from scripts.run.run_omip import _route_runoff_stack

    n_lat, n_lon = 6, 12
    g = create_latlon_grid(n_lat, n_lon=n_lon)
    area = np.asarray(g.area)
    lat_c = np.asarray(g.lat2d)
    lon_c = np.asarray(g.lon2d)
    mask = np.ones((n_lat, n_lon), dtype=bool)
    mask[:, 4:7] = False

    stack = np.zeros((3, n_lat, n_lon))
    stack[0, 2, 5] = 1.0e-3
    stack[1, 3, 5] = 2.0e-3
    stack[2, 4, 6] = 5.0e-4

    rmap = build_runoff_map(mask, area, lat_c, lon_c, radius_m=1.2e7)
    out = np.asarray(_route_runoff_stack(stack, rmap))
    assert out.shape == stack.shape
    for k in range(stack.shape[0]):
        assert float(np.sum(out[k] * area)) == pytest.approx(
            float(np.sum(stack[k] * area)), rel=1e-12)
        assert np.all(out[k][~mask] == 0.0)


# --- codex round-4 regressions ---------------------------------------------

def test_dz_ref_file_must_agree_with_H_max(tmp_path):
    """An external vertical grid whose total depth differs from --H-max
    silently rescales every full-depth column: the coordinate comes from the
    file, the bathymetry from --H-max."""
    import numpy as np

    from scripts.run.run_omip import (
        _validate_dz_ref_against_setup, load_dz_ref_file,
    )

    dz = np.full(8, 100.0)                      # 800 m total
    p = tmp_path / "levels.txt"
    p.write_text("\n".join(f"{v}" for v in dz))
    loaded = load_dz_ref_file(str(p))

    _validate_dz_ref_against_setup(loaded, 8, 800.0)          # agrees: fine
    with pytest.raises(SystemExit, match="sums to"):
        _validate_dz_ref_against_setup(loaded, 8, 5500.0)
    with pytest.raises(SystemExit, match="but --nlev"):
        _validate_dz_ref_against_setup(loaded, 47, 800.0)
    _validate_dz_ref_against_setup(None, 40, 5500.0)          # no file: no-op


def test_dz_ref_file_rejects_2d_input(tmp_path):
    """Ravelling a 2-D file would invent a vertical grid from its storage
    order rather than failing."""
    import numpy as np

    from scripts.run.run_omip import load_dz_ref_file

    p = tmp_path / "levels.npy"
    np.save(p, np.full((4, 2), 10.0))
    with pytest.raises(SystemExit, match="1-D"):
        load_dz_ref_file(str(p))


def test_runoff_routing_refused_on_mpas():
    """friver reaches MPAS through a non-conservative IDW interpolation, so
    routing there would conserve an already-wrong discharge."""
    import numpy as np

    from scripts.run.run_omip import _build_runoff_map_for_run

    args = parse_args(["--grid", "mpas", "--runoff-routing", "nearest"])
    with pytest.raises(SystemExit, match="not available on --grid mpas"):
        _build_runoff_map_for_run(args, object(), "mpas",
                                  np.ones((4, 4), dtype=bool))


def test_runoff_map_not_built_when_routing_is_off():
    import numpy as np

    from scripts.run.run_omip import _build_runoff_map_for_run

    args = parse_args(["--grid", "mpas"])
    assert _build_runoff_map_for_run(
        args, object(), "mpas", np.ones((4, 4), dtype=bool)) is None


def test_tripole_mesh_flags_parse():
    """--tripole-mesh (pathsep-joined split mesh) and
    --tripole-strip-north-rows (dead T-pivot halo row) reach args; defaults
    keep the registry mesh + the mesh as stored."""
    import os
    a = parse_args(["--grid", "tripole"])
    assert a.tripole_mesh is None and a.tripole_strip_north_rows == 0
    spec = os.pathsep.join(["h.nc", "z.nc", "m.nc"])
    a = parse_args(["--grid", "tripole", "--tripole-mesh", spec,
                    "--tripole-strip-north-rows", "1"])
    assert a.tripole_mesh == spec and a.tripole_strip_north_rows == 1
    assert a.tripole_fold_convention == "auto"
    assert a.tripole_closed_seas is None
    a = parse_args(["--grid", "tripole", "--tripole-closed-seas", "marmara,black_sea"])
    assert a.tripole_closed_seas == "marmara,black_sea"
    a = parse_args(["--grid", "tripole", "--tripole-mesh", spec,
                    "--tripole-fold-convention", "(n_lon-i)%n_lon"])
    assert a.tripole_fold_convention == "(n_lon-i)%n_lon"
    with pytest.raises(SystemExit):
        parse_args(["--grid", "tripole", "--tripole-fold-convention", "bogus"])


def test_spmd_sea_ice_guard_slab_only():
    """--enable-latlon-spmd + --jra55-sea-ice is allowed ONLY for the slab
    thermodynamic tile (dynamics none, one category); dynamics/ITD run their
    halo pads outside the sharded ocean body and must be refused."""
    from scripts.run.run_omip import _spmd_sea_ice_guard
    _spmd_sea_ice_guard("none", 1)                    # slab: allowed
    for dyn, ncat in (("evp", 1), ("mevp", 1), ("free_drift", 1), ("none", 3)):
        with pytest.raises(SystemExit, match="slab thermodynamic tile"):
            _spmd_sea_ice_guard(dyn, ncat)


def test_spmd_device_count_off_and_single_controller():
    from scripts.run.run_omip import _spmd_device_count
    off = build_config_from_args(parse_args(["--grid", "tripole"]))
    assert _spmd_device_count(off) == 1
    on = build_config_from_args(parse_args([
        "--grid", "tripole", "--enable-latlon-spmd", "--spmd-n-devices", "3"]))
    assert _spmd_device_count(on) == 3


def test_frazil_flag_round_trips_and_defaults_off():
    assert parse_args(["--grid", "mpas"]).frazil is False
    assert parse_args(["--grid", "mpas", "--frazil"]).frazil is True
    assert parse_args(["--grid", "mpas", "--frazil", "--no-frazil"]).frazil is False


def test_tke_card_round_trip_and_rejection():
    """--tke-card fesom2 selects the prognostic FESOM2 constant set; unknown
    cards are refused by argparse AND by the builder (dispatch hardening)."""
    import argparse

    import scripts.run.run_omip as run_omip

    args = run_omip.parse_args(["--vertical-mixing-scheme", "tke", "--tke-card", "fesom2"])
    vm = run_omip.build_vertical_mixing_config_from_args(args)
    assert vm.scheme == "tke"
    assert vm.tke.prognostic is True
    assert vm.tke.surface_flux_coeff == 3.75
    assert vm.tke.prandtl_mode == "richardson"
    assert vm.tke.enable_kappaH_profile is False

    dflt = run_omip.build_vertical_mixing_config_from_args(
        run_omip.parse_args(["--vertical-mixing-scheme", "tke"]))
    assert dflt.tke.prognostic is False
    assert dflt.tke.surface_flux_coeff == 1.0
    assert dflt.tke.prandtl_mode == "unit"

    with pytest.raises(SystemExit):
        run_omip.parse_args(["--tke-card", "bogus"])
    ns = run_omip.parse_args(["--vertical-mixing-scheme", "tke"])
    ns = argparse.Namespace(**{**vars(ns), "tke_card": "bogus"})
    with pytest.raises(ValueError, match="unknown --tke-card"):
        run_omip.build_vertical_mixing_config_from_args(ns)


def test_ic_from_fesom_mesh_round_trip():
    a = parse_args(["--grid", "mpas"])
    assert a.ic_from_fesom_mesh is None
    a = parse_args(["--grid", "tripole", "--woa-init", "--ic-from-fesom-mesh", "/meshes/forca20"])
    assert a.ic_from_fesom_mesh == "/meshes/forca20"
    assert a.woa_init is True
    assert a.ic_cache_dir is None
    a = parse_args(["--grid", "tripole", "--woa-init", "--ic-from-fesom-mesh", "/meshes/forca20",
                    "--ic-cache-dir", "/work/ic_cache"])
    assert a.ic_cache_dir == "/work/ic_cache"


def test_driver_forwards_ic_cache_dir_to_the_fesom_initializer():
    import inspect
    from scripts.run import run_omip
    src = inspect.getsource(run_omip.run_omip_single)
    i = src.index("init_ocean_from_fesom_mesh(")
    assert 'cache_dir=getattr(args, "ic_cache_dir", None)' in src[i:i + 600]


def test_kpp_cfl_cap_follows_the_run_dt():
    """KPPConfig.cfl_cap_dt_s must equal the dynamics dt (default 300 s
    matched only the MPAS default), so the driver sets it from --dt."""
    import inspect
    from scripts.run import run_omip
    cfg = build_config_from_args(parse_args(["--grid", "mpas", "--dt", "600"]))
    assert cfg.vertical_mixing.kpp.cfl_cap_dt_s == 300.0          # config default
    assert run_omip.with_kpp_cfl_dt(cfg, 600.0).vertical_mixing.kpp.cfl_cap_dt_s == 600.0
    src = inspect.getsource(run_omip.run_omip_single)
    i = src.index('dt = args.dt or GRID_DEFAULTS[grid_type]["dt"]')
    assert "run_config = with_kpp_cfl_dt(run_config, dt)" in src[i:i + 200]
    assert src.index("vertical_mixing=run_config.vertical_mixing") > i


def test_kpp_cfl_cap_explicit_value_disagreeing_with_dt_raises():
    """An explicitly set KPP CFL cap that disagrees with the run dt must not
    be silently overwritten; the effective cap is recorded in run_config.json."""
    import inspect
    from scripts.run import run_omip
    cfg = build_config_from_args(parse_args(["--grid", "mpas"]))
    vm = cfg.vertical_mixing
    user = cfg._replace(vertical_mixing=vm._replace(
        kpp=vm.kpp._replace(cfl_cap_dt_s=900.0)))
    with pytest.raises(ValueError, match="must use the run dt"):
        run_omip.with_kpp_cfl_dt(user, 600.0)
    assert run_omip.with_kpp_cfl_dt(user, 900.0).vertical_mixing.kpp.cfl_cap_dt_s == 900.0
    src = inspect.getsource(run_omip.run_omip_single)
    assert '"kpp_cfl_cap_dt_s": float(run_config.vertical_mixing.kpp.cfl_cap_dt_s)' in src


def test_epbl_scheme_takes_the_model_timestep():
    """ePBL's per-timestep TKE budget must use --dt, not a config default."""
    args = parse_args(["--grid", "latlon", "--dt", "900",
                       "--vertical-mixing-scheme", "epbl"])
    cfg = build_config_from_args(args)
    assert cfg.vertical_mixing.scheme == "epbl"
    assert cfg.vertical_mixing.epbl.dt_s == 900.0


def test_epbl_dt_mismatch_with_run_dt_raises():
    """A ePBL dt_s that disagrees with the resolved run dt must raise."""
    import inspect
    from scripts.run import run_omip
    cfg = build_config_from_args(parse_args(
        ["--grid", "latlon", "--dt", "900", "--vertical-mixing-scheme", "epbl"]))
    with pytest.raises(ValueError, match="900.0 s but the run timestep is 600.0 s"):
        run_omip.check_epbl_dt(cfg, 600.0)
    run_omip.check_epbl_dt(cfg, 900.0)
    src = inspect.getsource(run_omip.run_omip_single)
    assert "check_epbl_dt(run_config, dt)" in src


def test_epbl_scheme_without_dt_raises():
    args = parse_args(["--grid", "latlon", "--vertical-mixing-scheme", "epbl"])
    with pytest.raises(ValueError, match="explicit --dt"):
        build_config_from_args(args)


def test_woa_variable_and_month_flags_round_trip():
    args = parse_args(["--grid", "latlon", "--woa-t-var", "ptemp_an",
                       "--woa-s-var", "s_an", "--woa-month", "1",
                       "--monthly-mld-sst"])
    assert (args.woa_t_var, args.woa_s_var, args.woa_month) == (
        "ptemp_an", "s_an", 1)
    assert args.monthly_mld_sst is True
    d = parse_args(["--grid", "latlon"])
    assert (d.woa_t_var, d.woa_s_var, d.woa_month, d.monthly_mld_sst) == (
        None, None, None, False)


def test_monthly_writer_month_boundaries_and_means(tmp_path):
    """Samples are binned by 365-day-calendar month and averaged."""
    import numpy as np
    import xarray as xr
    from types import SimpleNamespace

    from scripts.run.run_omip import MonthlyMldSstWriter

    assert MonthlyMldSstWriter.month_of(1.0) == (0, 1)
    assert MonthlyMldSstWriter.month_of(31.0) == (0, 1)
    assert MonthlyMldSstWriter.month_of(32.0) == (0, 2)
    assert MonthlyMldSstWriter.month_of(365.0) == (0, 12)
    assert MonthlyMldSstWriter.month_of(366.0) == (1, 1)

    nz = 4
    zc = SimpleNamespace(z_half_ref=-np.array([0.0, 10.0, 20.0, 40.0, 80.0]))
    w = MonthlyMldSstWriter(tmp_path / "m.nc", z_coord=zc,
                            lat_deg=np.array([0.0]), lon_deg=np.array([0.0, 1.0]),
                            io_rank=True, multiproc=False)

    def st(sst):
        T = np.full((1, 2, nz), 5.0)
        T[..., 0] = sst
        f = lambda a: SimpleNamespace(data=a)
        return SimpleNamespace(T=f(T), S=f(np.full((1, 2, nz), 35.0)),
                               land_mask=f(np.array([[1.0, 0.0]])),
                               H_bathy=f(np.full((1, 2), 80.0)))

    w.add(st(10.0), 30.0)
    w.add(st(20.0), 31.0)        # still January
    w.add(st(7.0), 32.0)         # February
    w.close()
    ds = xr.open_dataset(tmp_path / "m.nc")
    assert list(ds.month.values) == [1, 2]
    assert ds.sst.values[0, 0, 0] == 15.0 and ds.sst.values[1, 0, 0] == 7.0
    assert np.isnan(ds.sst.values[0, 0, 1])          # land
    assert np.isfinite(ds.mld.values[0, 0, 0])


def _monthly_writer_and_state(path):
    import numpy as np
    from types import SimpleNamespace

    from scripts.run.run_omip import MonthlyMldSstWriter

    zc = SimpleNamespace(z_half_ref=-np.array([0.0, 10.0, 20.0, 40.0, 80.0]))

    def make(io_rank=True, multiproc=False):
        return MonthlyMldSstWriter(path, z_coord=zc, lat_deg=np.array([0.0]),
                                   lon_deg=np.array([0.0, 1.0]),
                                   io_rank=io_rank, multiproc=multiproc)

    def st(sst):
        T = np.full((1, 2, 4), 5.0)
        T[..., 0] = sst
        f = lambda a: SimpleNamespace(data=a)
        return SimpleNamespace(T=f(T), S=f(np.full((1, 2, 4), 35.0)),
                               land_mask=f(np.array([[1.0, 0.0]])),
                               H_bathy=f(np.full((1, 2), 80.0)))
    return make, st


def test_monthly_writer_restart_continues_exactly(tmp_path):
    """#2182: a run checkpointed mid-February and resumed into the same
    folder writes the same file as one uninterrupted run, even when the
    killed first leg had run past the checkpoint and flushed February."""
    import numpy as np
    import xarray as xr

    samples = [(10.0, 15.0), (20.0, 31.0), (7.0, 45.0), (9.0, 50.0),
               (11.0, 59.0), (3.0, 60.0)]
    make, st = _monthly_writer_and_state(tmp_path / "one.nc")
    w = make()
    for sst, day in samples:
        w.add(st(sst), day)
    w.close()
    ref = xr.open_dataset(tmp_path / "one.nc").load()

    path = tmp_path / "two.nc"
    make, st = _monthly_writer_and_state(path)
    w = make()
    for sst, day in samples[:3]:                # checkpoint at day 45
        w.add(st(sst), day)
    payload = w.restart_payload()
    for sst, day in samples[3:]:                # killed leg: flushes Feb
        w.add(st(sst), day)
    w2 = make()
    w2.resume(45.0, payload)
    for sst, day in samples[3:]:
        w2.add(st(sst), day)
    w2.close()
    got = xr.open_dataset(path).load()
    assert list(got.month.values) == list(ref.month.values) == [1, 2, 3]
    np.testing.assert_array_equal(got.sst.values, ref.sst.values)
    np.testing.assert_array_equal(got.mld.values, ref.mld.values)


def test_monthly_writer_restart_refusals(tmp_path):
    """#2182: a restart without the in-flight keys (day > 0), or with the
    monthly file gone past the first month, is refused."""
    import pytest

    make, st = _monthly_writer_and_state(tmp_path / "m.nc")
    with pytest.raises(ValueError, match="in-flight"):
        make().resume(10.0, {})
    make().resume(0.0, {})                       # fresh start: nothing lost
    w = make()
    w.add(st(10.0), 20.0)
    w.add(st(7.0), 40.0)                         # flushes January
    (tmp_path / "m.nc").unlink()
    with pytest.raises(ValueError, match="missing"):
        make().resume(40.0, w.restart_payload())
    import xarray as xr
    w3 = make()                                  # Jan + Feb flushed
    for sst, day in ((1.0, 20.0), (2.0, 40.0), (3.0, 70.0)):
        w3.add(st(sst), day)
    payload = w3.restart_payload()
    with xr.open_dataset(tmp_path / "m.nc") as ds:     # truncate: Jan only
        ds.load().isel(time=[0]).to_netcdf(tmp_path / "t.nc")
    (tmp_path / "t.nc").replace(tmp_path / "m.nc")
    with pytest.raises(ValueError, match="holds 1"):
        make().resume(70.0, payload)
    sparse = make()                              # first sample in February
    sparse.add(st(7.0), 40.0)                    # (diag cadence > 31 days)
    sparse.resume(60.0, sparse.restart_payload())   # nothing flushed: fine


def test_restart_npz_carries_the_monthly_payload():
    """The checkpoint writer adds the active writer's payload, and
    run_omip_single wires and clears it."""
    import inspect
    from scripts.run import run_omip

    assert "_RESTART_EXTRA_PAYLOAD[0]()" in inspect.getsource(
        run_omip._save_restart)
    src = inspect.getsource(run_omip.run_omip_single)
    assert "_RESTART_EXTRA_PAYLOAD[0] = _monthly.restart_payload" in src
    assert "_monthly.resume(" in src
    # The fresh-run refusal precedes the first write into the run folder.
    i = src.index("MonthlyMldSstWriter.start_fresh(_monthly_path)")
    assert ('    if (getattr(args, "monthly_mld_sst", False) and args.restart '
            'is None\n            and grid_type == "latlon"\n'
            '            and args.forcing_mode == "jra55_do_tropical"):\n'
            ) in src
    assert "MonthlyMldSstWriter(\n            _monthly_path," in src
    assert i < src.index("config_dir.mkdir(")
    assert i < src.index("write_run_manifest_on_root(")


def test_monthly_writer_fresh_run_refuses_existing_file(tmp_path):
    """#2182: a fresh run into a folder that already holds the monthly file
    refuses to start instead of overwriting it; an empty folder is fine."""
    import pytest

    from scripts.run.run_omip import MonthlyMldSstWriter

    path = tmp_path / "m.nc"
    MonthlyMldSstWriter.start_fresh(path)        # no file yet: fine
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="already exists") as err:
        MonthlyMldSstWriter.start_fresh(path)
    assert "Pass --restart" in str(err.value)       # says how to proceed


def test_checkpoint_npz_round_trips_the_monthly_payload(tmp_path):
    """The real checkpoint writer stores the active writer's in-flight month
    and a writer resumed from that npz continues it."""
    import numpy as np
    from collections import namedtuple
    from types import SimpleNamespace

    from scripts.run import run_omip

    make, st = _monthly_writer_and_state(tmp_path / "m.nc")
    w = make()
    w.add(st(10.0), 15.0)
    w.add(st(20.0), 20.0)
    state = namedtuple("St", ["T"])(SimpleNamespace(data=np.ones((1, 2, 4))))
    run_omip._RESTART_EXTRA_PAYLOAD[0] = w.restart_payload
    try:
        fname = run_omip._save_restart(state, 20.0, 40, tmp_path / "rst")
    finally:
        run_omip._RESTART_EXTRA_PAYLOAD[0] = None
    run_omip._join_restart_writer()
    w2 = make()
    with np.load(fname) as z:                 # the NpzFile, as the driver
        w2.resume(float(z["time_days"]), z)
    assert (w2.month, w2.n) == (w.month, w.n) == ((0, 1), 2)
    np.testing.assert_array_equal(w2.sum_sst, w.sum_sst)
    np.testing.assert_array_equal(w2.sum_mld, w.sum_mld)


def test_monthly_writer_only_the_io_rank_writes(tmp_path):
    """#2237: a non-I/O rank accumulates the same months but writes nothing;
    the I/O rank writes them."""
    import numpy as np

    make, st = _monthly_writer_and_state(tmp_path / "m.nc")
    other = make(io_rank=False, multiproc=True)
    other.add(st(10.0), 15.0)
    other.add(st(20.0), 40.0)          # month 2 starts: month 1 flushed
    other.close()
    assert not (tmp_path / "m.nc").exists()
    assert not (tmp_path / "m.nc.tmp").exists()
    assert len(other.done) == 2
    root = make(io_rank=True, multiproc=True)
    root.add(st(10.0), 15.0)
    root.close()
    assert (tmp_path / "m.nc").exists()
    np.testing.assert_array_equal(root.done[0][2], other.done[0][2])


def test_monthly_writer_failed_write_warns_only_multiprocess(tmp_path,
                                                             monkeypatch,
                                                             capsys):
    """#2237: in a multi-process run a failed rank-0 write warns and the run
    continues (the next flush rewrites every month); single-process raises."""
    import os

    import pytest

    from scripts.run import run_omip

    make, st = _monthly_writer_and_state(tmp_path / "m.nc")
    real = os.replace

    def boom(*a):
        raise OSError("disk full")

    monkeypatch.setattr(run_omip.os, "replace", boom)
    single = make()
    single.add(st(10.0), 15.0)
    with pytest.raises(OSError, match="disk full"):
        single.close()
    multi = make(multiproc=True)
    multi.add(st(10.0), 15.0)
    multi.add(st(20.0), 40.0)          # month 1 flush fails: warning
    assert "WARNING" in capsys.readouterr().out
    monkeypatch.setattr(run_omip.os, "replace", real)
    multi.close()                      # month 2 flush rewrites both months
    import xarray as xr
    with xr.open_dataset(tmp_path / "m.nc") as ds:
        assert ds.sizes["time"] == 2


def test_run_omip_passes_the_io_rank_to_the_monthly_writer():
    """#2237: the run builds the writer with the I/O-rank gate."""
    import inspect

    from scripts.run import run_omip

    src = inspect.getsource(run_omip.run_omip_single)
    assert ("io_rank=jax.process_index() == 0,\n"
            "            multiproc=jax.process_count() > 1)") in src


_JRA = ["--forcing-mode", "jra55_do_tropical"]
_BATHY = ["--bathymetry", "/x/etopo.nc"]
_J2 = ["--sw-penetration", "jerlov_2band", "--water-type", "IB"]


@pytest.mark.parametrize("argv,match", [
    (["--grid", g, "--water-type", "IB"], "--water-type has no effect")
    for g in ("latlon", "mpas", "tripole", "cubed_sphere", "spectral")
] + [
    (["--grid", "latlon", *_JRA, *_J2], "jerlov_2band is read only"),            # flat: physics=None
    (["--grid", "latlon", *_BATHY, *_J2], "jerlov_2band is read only"),          # restoring
    (["--grid", "mpas", *_J2], "jerlov_2band is read only"),
    (["--grid", "tripole", *_J2], "jerlov_2band is read only"),
    (["--grid", "cubed_sphere", *_JRA, *_J2], "jerlov_2band is read only"),
    (["--grid", "latlon", *_JRA, *_BATHY, "--sw-penetration", "sweeney_2band"], "sweeney_2band"),
    (["--grid", "mpas", "--sw-penetration", "sweeney_2band"], "sweeney_2band"),
] + [
    (["--grid", "tripole", *_JRA, "--sw-penetration", s, "--water-type", "IB"],
     "--water-type has no effect") for s in ("sweeney_2band", "ohlmann_2003")
] + [
    (["--grid", "latlon", "--chl-clim", "/x/chl.nc"], "--chl-clim is read only"),
    (["--grid", "latlon", *_JRA, *_BATHY, *_J2, "--chl-clim", "/x/chl.nc"],
     "--chl-clim is read only"),
])
def test_unread_shortwave_options_are_refused(argv, match):
    args = parse_args(argv)
    with pytest.raises(ValueError, match=match):
        check_shortwave_options(args, args.grid)


@pytest.mark.parametrize("argv", [
    ["--grid", "latlon"],
    ["--grid", "latlon", *_JRA, *_BATHY, *_J2],
    ["--grid", "mpas", *_JRA, *_J2],
    ["--grid", "tripole", *_JRA, *_J2],
    ["--grid", "mpas", *_JRA, "--sw-penetration", "sweeney_2band"],
    ["--grid", "tripole", *_JRA, "--sw-penetration", "sweeney_2band"],
    ["--grid", "tripole", *_JRA, "--sw-penetration", "ohlmann_2003", "--chl-clim", "/x/chl.nc"],
])
def test_read_shortwave_options_pass(argv):
    args = parse_args(argv)
    check_shortwave_options(args, args.grid)


def _latlon_bathy(**kw):
    return _create_setup("latlon", "18x36", 12, 600.0, "none", kw.pop("water_type", "II"),
                         use_bathymetry=True, forcing_mode="jra55_do_tropical", **kw)


def test_latlon_setup_puts_the_vertical_part_of_redi_into_the_implicit_solve():
    for solve in (True, False):
        assert _latlon_bathy(implicit_vertical_mixing=solve)[2].gm_redi.implicit_K33 is solve


def test_latlon_setup_routes_shortwave_scheme_and_water_type():
    from legoesm.ocean.physics.surface_forcing.config import SurfaceForcingConfig
    sf = _latlon_bathy(water_type="IB", sw_scheme="jerlov_2band")[2].physics.surface_forcing
    assert (sf.shortwave_scheme, sf.shortwave_water_type) == ("jerlov_2band", "IB")
    assert _latlon_bathy()[2].physics.surface_forcing == SurfaceForcingConfig()


def test_latlon_routed_shortwave_column_gains_post_albedo_shortwave():
    """The column gains exactly the post-albedo shortwave the lane hands over,
    on the requested water type's profile."""
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.ocean.eos import c_sw, rho_0
    from legoesm.ocean.physics.shortwave_penetration import (
        JERLOV_PENETRATING_FRACTION, JERLOV_TYPES)
    from legoesm.ocean.state import OceanSurfaceForcing
    from legoesm.ocean.vertical import compute_layer_thickness

    prev = get_policy()
    apply_run_precision(parse_args(["--grid", "latlon"]))
    try:
        grid, z, _, model, _ = _latlon_bathy(water_type="IB", sw_scheme="jerlov_2band")
        state = _init_rest_state("latlon", grid, z, H_max=600.0)
        shape = state.T.data.shape[:2]
        sw_net = np.full(shape, 200.0 * (1.0 - 0.06))
        zero = jnp.zeros(shape)
        sf = OceanSurfaceForcing(sw_down=jnp.asarray(sw_net), q_net=jnp.asarray(sw_net),
                                 tau_x=zero, tau_y=zero)
        def dT_dt(forcing):
            return np.asarray(model.tendencies(state, surface_forcing=forcing).dT_dt.data)

        routed = dT_dt(sf)
        none = dT_dt(sf._replace(sw_down=zero, q_net=zero))
        # Same q_net, so same vertical mixing: the difference is the profile alone.
        all_at_top = dT_dt(sf._replace(sw_down=None))
        h = np.asarray(compute_layer_thickness(state.eta.data, state.H_bathy.data, z))
        wet = np.asarray(state.land_mask.data) > 0.5
        assert wet.any()
    finally:
        set_policy(prev)
    gained = rho_0 * c_sw * h * (routed - none)
    np.testing.assert_allclose(gained.sum(axis=-1)[wet], sw_net[wet], rtol=1e-9)
    p = JERLOV_TYPES["IB"]
    below_top = (p.R * np.exp(-h[..., 0] / p.zeta1)
                 + (1.0 - p.R) * np.exp(-h[..., 0] / p.zeta2))
    np.testing.assert_allclose(
        (rho_0 * c_sw * h * (routed - all_at_top))[..., 0][wet],
        -(sw_net * JERLOV_PENETRATING_FRACTION * below_top)[wet], rtol=1e-9)
