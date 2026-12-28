"""Exercise the Seifert–Beheng variant through the driver config builders."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


_ROOT = Path(__file__).resolve().parents[2]
_DECK = _ROOT / "config/aimip/sweep/stage1/combo_micro_seifert_beheng_icon_2mom/suite.yaml"
_VARIANT_FLAG = ["--seifert-beheng-variant", "icon_2mom"]
_FLAG = ["--microphysics", "seifert_beheng", *_VARIANT_FLAG]
_ICON_OPTIONS = ["--icon-2mom-lprogmelt", "--icon-2mom-luse-mu-dm-rain"]
_WRONG_SCHEME = ["--microphysics", "kessler", *_VARIANT_FLAG]
_CLI_ERROR = "requires --microphysics seifert_beheng"
_AIMIP_ERROR = "requires aimip_microphysics='seifert_beheng'"


@pytest.fixture
def load_driver(monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT / "scripts/run"))
    monkeypatch.syspath_prepend(str(_ROOT / "scripts/validate"))
    return importlib.import_module


class _ConfigReached(Exception):
    """Stop a CLI test at the configuration hand-off."""


@pytest.mark.parametrize("enabled", [False, True])
def test_run_coupled_seifert_beheng_variant(load_driver, enabled):
    mod = load_driver("run_coupled")
    args = mod.build_parser().parse_args(_FLAG + (_ICON_OPTIONS if enabled else []))
    cfg = mod._coupled_atm_config(args)
    assert cfg.seifert_beheng_variant == "icon_2mom"
    assert cfg.icon_2mom_lprogmelt is enabled
    assert cfg.icon_2mom_luse_mu_Dm_rain is enabled


def test_run_coupled_seifert_beheng_variant_requires_matching_scheme(load_driver):
    mod = load_driver("run_coupled")
    args = mod.build_parser().parse_args(["--ic", "standard", *_WRONG_SCHEME])
    with pytest.raises(ValueError, match="requires microphysics='seifert_beheng'"):
        mod._coupled_atm_config(args).validate_strict()


def test_experiment_flags_seifert_beheng_variant_requires_matching_scheme():
    from legoesm.atmosphere.physics.microphysics.config import (
        KesslerConfig, apply_microphysics_experiment_flags,
    )

    with pytest.raises(ValueError, match="requires microphysics='seifert_beheng'"):
        apply_microphysics_experiment_flags(
            KesslerConfig(), "kessler", seifert_beheng_variant="icon_2mom")


@pytest.mark.parametrize("enabled", [False, True])
def test_run_rcemip_plane_seifert_beheng_variant(load_driver, enabled):
    mod = load_driver("run_rcemip_plane")
    args = mod.parse_args(_FLAG + (_ICON_OPTIONS if enabled else []))
    cfg = mod._build_microphysics_config(
        args.microphysics, seifert_beheng_variant=args.seifert_beheng_variant,
        icon_2mom_lprogmelt=args.icon_2mom_lprogmelt,
        icon_2mom_luse_mu_Dm_rain=args.icon_2mom_luse_mu_Dm_rain)
    assert cfg.seifert_beheng.variant == "icon_2mom"
    assert cfg.seifert_beheng.icon_2mom_lprogmelt is enabled
    assert cfg.seifert_beheng.icon_2mom_luse_mu_Dm_rain is enabled


def test_run_rcemip_plane_seifert_beheng_variant_requires_matching_scheme(load_driver):
    mod = load_driver("run_rcemip_plane")
    args = mod.parse_args(["--microphysics", "none", *_VARIANT_FLAG])
    with pytest.raises(ValueError, match=_CLI_ERROR):
        mod._build_microphysics_config(
            args.microphysics, seifert_beheng_variant=args.seifert_beheng_variant)


def test_run_rce_mpi_icon_2mom_options(load_driver, monkeypatch):
    pytest.importorskip("mpi4py.MPI")
    mod = load_driver("run_rce_mpi_long")
    monkeypatch.setattr(sys, "argv", [mod.__file__, *_FLAG, *_ICON_OPTIONS])
    leaf = mod.microphysics_config_for_args(mod.parse_args()).seifert_beheng
    assert leaf.icon_2mom_lprogmelt and leaf.icon_2mom_luse_mu_Dm_rain


@pytest.mark.parametrize("grid", ["mpas", "cubed_sphere"])
def test_run_rcemip_long_icon_2mom_options(grid, load_driver, monkeypatch, tmp_path):
    mod = load_driver("run_rcemip_long")

    def check_config(*_, microphysics_config, **kwargs):
        leaf = microphysics_config.seifert_beheng
        assert leaf.icon_2mom_lprogmelt and leaf.icon_2mom_luse_mu_Dm_rain
        raise _ConfigReached

    monkeypatch.setattr(mod, "_run_mpas", check_config)
    monkeypatch.setattr(sys, "argv", [
        mod.__file__, "--grid", grid, "--moist", "--output", str(tmp_path),
        *_FLAG, *_ICON_OPTIONS,
    ])
    if grid == "mpas":
        with pytest.raises(_ConfigReached):
            mod.main()
    else:
        with pytest.raises(ValueError, match="nonhydrostatic cube adapter is retired"):
            mod.main()


@pytest.mark.parametrize("name", ("gate", "lba"))
@pytest.mark.parametrize("wrong_scheme", (False, True), ids=("round_trip", "wrong_scheme"))
def test_run_sam_plane_seifert_beheng_variant(
    name, wrong_scheme, load_driver, monkeypatch, tmp_path,
):
    mod = load_driver(f"run_{name}_plane")
    setup = SimpleNamespace(
        height_coord=SimpleNamespace(H=1.0, dz=np.ones(1)), sst=1.0, p_sfc_pa=1.0,
        coriolis=False, latitude=0.0, sfc=None,
    )
    builder = "build_gate_ideal_setup" if name == "gate" else "build_lba_setup"
    monkeypatch.setattr(mod, builder, lambda *args, **kwargs: setup)
    monkeypatch.setattr(mod, "make_flat_plane_terrain_metric", lambda *_: None)
    monkeypatch.setattr(mod, "PlaneCompressibleEulerModel", lambda *_: None)
    monkeypatch.setattr(mod.rcp, "cfl_guard", lambda *args, **kwargs: None)
    monkeypatch.setattr(mod.rcp, "_build_radiation_config", lambda *args, **kwargs: None)
    if name == "lba":
        monkeypatch.setattr(mod, "surface_at_day", lambda *_: {"shf": 0, "lhf": 0})
    build_config = mod.rcp._build_microphysics_config

    def check_config(*args, **kwargs):
        cfg = build_config(*args, **kwargs)
        if not wrong_scheme:
            assert cfg.seifert_beheng.variant == "icon_2mom"
            assert cfg.seifert_beheng.icon_2mom_lprogmelt
            assert cfg.seifert_beheng.icon_2mom_luse_mu_Dm_rain
        raise _ConfigReached

    monkeypatch.setattr(mod.rcp, "_build_microphysics_config", check_config)
    monkeypatch.setattr(sys, "argv", [
        mod.__file__, *(_WRONG_SCHEME if wrong_scheme else _FLAG + _ICON_OPTIONS),
        "--case-dir", str(tmp_path), "--output", str(tmp_path),
    ])
    with pytest.raises(ValueError if wrong_scheme else _ConfigReached,
                       match=_CLI_ERROR if wrong_scheme else None):
        mod.main()


@pytest.mark.parametrize("name", ("bomex", "dycoms", "rico"))
@pytest.mark.parametrize("wrong_scheme", (False, True), ids=("round_trip", "wrong_scheme"))
def test_run_les_seifert_beheng_variant(name, wrong_scheme, load_driver, monkeypatch, tmp_path):
    from legoesm.atmosphere.physics.microphysics.config import SeifertBehengConfig

    mod = load_driver(f"run_{name}_les")
    grid = SimpleNamespace(dx=1.0, dz=1.0, z_f=np.arange(2, dtype=float),
                           cfg=SimpleNamespace(condensate_slots=(1, 2)))
    setup = (grid, None, None, {"sfc": {"sst": 1.0}})
    if name == "rico":
        monkeypatch.setattr(mod.bx, "build", lambda *_, **__: (*setup, None))
        monkeypatch.setattr(mod, "read_sam_snd", lambda *_: SimpleNamespace(pres0=1.0))
    elif name == "bomex":
        monkeypatch.setattr(mod, "build", lambda *_, **__: (*setup, None))
    else:
        monkeypatch.setattr(mod, "build", lambda *_: setup)

    def check_config(cfg, *_, **kwargs):
        if not wrong_scheme:
            assert cfg.scheme == "seifert_beheng"
            assert cfg.seifert_beheng == SeifertBehengConfig(
                variant="icon_2mom", icon_2mom_lprogmelt=True, icon_2mom_luse_mu_Dm_rain=True)
            assert kwargs["z_f"] is grid.z_f
        assert kwargs["condensate_slots"] is grid.cfg.condensate_slots
        raise _ConfigReached

    monkeypatch.setattr(mod, "make_les_microphysics_fn", check_config)
    monkeypatch.setattr(sys, "argv", [
        mod.__file__, *(_WRONG_SCHEME if wrong_scheme else _FLAG + _ICON_OPTIONS),
        "--output", str(tmp_path),
    ])
    with pytest.raises(ValueError if wrong_scheme else _ConfigReached,
                       match=_CLI_ERROR if wrong_scheme else None):
        mod.main()


@pytest.mark.parametrize("enabled", [False, True])
def test_run_aimip_latlon_seifert_beheng_variant(load_driver, enabled):
    mod = load_driver("run_aimip_latlon")
    args = mod.build_parser().parse_args(_FLAG + (_ICON_OPTIONS if enabled else []))
    cfg = mod.build_latlon_config(args)
    assert cfg.seifert_beheng_variant == "icon_2mom"
    assert cfg.icon_2mom_lprogmelt is enabled
    assert cfg.icon_2mom_luse_mu_Dm_rain is enabled


def test_run_aimip_latlon_seifert_beheng_variant_requires_matching_scheme(load_driver):
    mod = load_driver("run_aimip_latlon")
    args = mod.build_parser().parse_args(_WRONG_SCHEME)
    with pytest.raises(ValueError, match=_CLI_ERROR):
        mod.build_latlon_config(args)


def test_aimip_factory_seifert_beheng_variant_requires_matching_scheme(monkeypatch):
    from legoesm.atmosphere.physics import combined
    from legoesm.training.aimip_params import (
        AIMIPClassicalParams, make_aimip_classical_spectral_physics,
    )

    monkeypatch.setattr(combined, "make_physics", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="requires microphysics='seifert_beheng'"):
        make_aimip_classical_spectral_physics(
            AIMIPClassicalParams.from_defaults(), None, 1.0,
            convection_scheme="zhang_mcfarlane",
            microphysics_scheme="sundqvist", seifert_beheng_variant="icon_2mom")


@pytest.mark.parametrize("lwf", [False, True])
@pytest.mark.usefixtures("float64")
def test_run_aimip_spectral_refuses_seifert_beheng_icon_2mom(load_driver, monkeypatch, tmp_path, lwf):
    from legoesm.atmosphere.physics import combined
    from legoesm.training import aimip_spatial, neural_gcm_spectral

    mod = load_driver("run_aimip")
    suite = mod._load_yaml(_DECK)
    config = mod._merge(mod._load_yaml(_ROOT / suite["base"]),
                        mod._load_yaml(_DECK.with_name("variant_classical.yaml")))
    config = mod._apply_smoke_overrides(config)
    config.update(
        output_dir=str(tmp_path), aimip_variant="classical", aimip_rad_update_interval=1)
    if lwf:
        config["aimip_icon_2mom_lprogmelt"] = True
        with pytest.raises(ValueError, match="warm tracers only.*qgl/qhl"):
            mod._build_spectral_config(config)
        return
    spec_cfg = mod._build_spectral_config(config)

    def check_config(cfg, **kwargs):
        assert cfg.microphysics.scheme == "seifert_beheng"
        assert cfg.microphysics.seifert_beheng.variant == "icon_2mom"
        raise _ConfigReached

    monkeypatch.setattr(combined, "make_physics", check_config)
    monkeypatch.setattr(aimip_spatial, "grid_with_land_fraction", lambda grid, land: grid)
    monkeypatch.setattr(neural_gcm_spectral, "load_training_data",
                        lambda *args, **kwargs: ([], [], []))
    monkeypatch.setattr(neural_gcm_spectral, "_train_spectral_loop",
                        lambda params, make_physics, grid, *args, **kwargs: make_physics(params, grid))
    with pytest.raises(ValueError, match="warm tracers only.*n_inact"):
        mod._train_aimip_classical(spec_cfg, "", cfg=config)


def test_aimip_spectral_config_seifert_beheng_variant_requires_matching_scheme(
    load_driver, tmp_path,
):
    mod = load_driver("run_aimip")
    suite = mod._load_yaml(_DECK)
    config = mod._merge(mod._load_yaml(_ROOT / suite["base"]),
                        mod._load_yaml(_DECK.with_name("variant_classical.yaml")))
    config.update(
        output_dir=str(tmp_path), aimip_variant="classical", aimip_microphysics="sundqvist",
    )
    with pytest.raises(ValueError, match=_AIMIP_ERROR):
        mod._build_spectral_config(config)


@pytest.mark.parametrize("name", ("finetune", "inference"))
def test_aimip_amip_seifert_beheng_variant_requires_matching_scheme(name, load_driver, monkeypatch):
    mod = load_driver(f"run_aimip_amip_{name}")
    merged_cfg = mod._merged_cfg

    def mismatched_cfg(*args):
        return dict(merged_cfg(*args), aimip_microphysics="sundqvist")

    def stop_before_setup(*args, **kwargs):
        raise _ConfigReached

    monkeypatch.setattr(mod, "_merged_cfg", mismatched_cfg)
    monkeypatch.setattr(mod, "_build_spec_cfg", stop_before_setup)
    monkeypatch.setattr(sys, "argv", [mod.__file__, "--suite", str(_DECK)])
    with pytest.raises(ValueError, match=_AIMIP_ERROR):
        mod.main()


@pytest.mark.parametrize("name", ("finetune", "inference"))
@pytest.mark.usefixtures("float64")
def test_run_aimip_amip_seifert_beheng_variant(name, load_driver, monkeypatch, tmp_path):
    from legoesm.atmosphere.physics import physics_state
    from legoesm.ml import checkpoint_io, training
    from legoesm.training import (
        aimip_amip_forcing, aimip_params, aimip_spatial, era5_to_state,
        neural_gcm_spectral,
    )

    mod = load_driver(f"run_aimip_amip_{name}")
    monkeypatch.setattr(aimip_amip_forcing, "regrid_monthly_forcing_to_gaussian",
                        lambda *args, **kwargs: (None, np.zeros(1), None, np.zeros(1)))
    monkeypatch.setattr(aimip_amip_forcing, "open_arco_era5", lambda: None)
    monkeypatch.setattr(aimip_spatial, "era5_land_fraction", lambda grid: None)
    monkeypatch.setattr(aimip_spatial, "grid_with_land_fraction", lambda grid, land: grid)
    monkeypatch.setattr(checkpoint_io, "check_dycore_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "load_checkpoint", lambda params, path: params)
    monkeypatch.setattr(era5_to_state, "load_era5_ic", lambda *args: None)
    monkeypatch.setattr(era5_to_state, "era5_terrain_product", lambda *args: None)
    monkeypatch.setattr(era5_to_state, "era5_to_spectral_carry", lambda *args, **kwargs: None)
    monkeypatch.setattr(neural_gcm_spectral, "carry_to_spectral_state", lambda *args: None)

    def check_factory(*args, **kwargs):
        assert kwargs["microphysics_scheme"] == "seifert_beheng"
        assert kwargs["seifert_beheng_variant"] == "icon_2mom"
        return None, None

    def check_config(ncol, nlev, cfg):
        assert cfg.microphysics.scheme == "seifert_beheng"
        assert cfg.microphysics.seifert_beheng.variant == "icon_2mom"
        raise _ConfigReached

    monkeypatch.setattr(aimip_params, "make_aimip_classical_spectral_physics", check_factory)
    monkeypatch.setattr(physics_state, "init_physics_state", check_config)
    output_flag = "--out-ckpt" if name == "finetune" else "--out"
    monkeypatch.setattr(sys, "argv", [
        mod.__file__, "--suite", str(_DECK), output_flag, str(tmp_path / "out.eqx"),
    ])
    with pytest.raises(_ConfigReached):
        mod.main()


def test_run_aimip_headtohead_seifert_beheng_variant(load_driver, tmp_path):
    import yaml

    mod = load_driver("run_aimip_headtohead_t106")
    overrides = yaml.safe_load(_DECK.with_name("variant_classical.yaml").read_text())
    config = yaml.safe_load(mod._write_base_yaml(tmp_path, overrides).read_text())
    assert config["aimip_microphysics"] == "seifert_beheng"
    assert config["aimip_seifert_beheng_variant"] == "icon_2mom"


def test_run_aimip_headtohead_seifert_beheng_variant_requires_matching_scheme(
    load_driver, tmp_path,
):
    import yaml

    mod = load_driver("run_aimip_headtohead_t106")
    overrides = yaml.safe_load(_DECK.with_name("variant_classical.yaml").read_text())
    overrides["aimip_microphysics"] = "sundqvist"
    with pytest.raises(ValueError, match=_AIMIP_ERROR):
        mod._write_base_yaml(tmp_path, overrides)


def test_run_aimip_wb2_eval_seifert_beheng_variant(load_driver, monkeypatch):
    import yaml
    from legoesm.training import aimip_params, aimip_spatial

    mod = load_driver("run_aimip_wb2_eval")
    config = yaml.safe_load(_DECK.with_name("variant_classical.yaml").read_text())
    monkeypatch.setattr(aimip_spatial, "era5_land_fraction", lambda *args, **kwargs: None)
    monkeypatch.setattr(aimip_spatial, "grid_with_land_fraction", lambda grid, land: grid)

    def check_factory(*args, **kwargs):
        assert kwargs["microphysics_scheme"] == "seifert_beheng"
        assert kwargs["seifert_beheng_variant"] == "icon_2mom"
        raise _ConfigReached

    monkeypatch.setattr(aimip_params, "make_aimip_classical_spectral_physics", check_factory)
    with pytest.raises(_ConfigReached):
        mod._build_rollout_fn("classical", None, config, SimpleNamespace(dt=1.0),
                              None, None, None, None, None)


@pytest.mark.usefixtures("float64")
def test_run_aimip_pressure_spinup_seifert_beheng_variant(load_driver, monkeypatch):
    from evaluations import wb_era5_cases
    from legoesm.ml import checkpoint_io
    from legoesm.training import aimip_params, aimip_spatial

    mod = load_driver("aimip_pressure_spinup")
    trainer = load_driver("run_aimip")
    build_spec = trainer._build_spectral_config

    def build_smoke_spec(cfg):
        cfg = trainer._apply_smoke_overrides(cfg)
        cfg["output_dir"] = str(_DECK.parent)
        return build_spec(cfg)

    monkeypatch.setattr(trainer, "_build_spectral_config", build_smoke_spec)
    monkeypatch.setattr(mod, "_load_run_aimip", lambda: trainer)
    monkeypatch.setattr(wb_era5_cases, "build_forecast_cases", lambda *args, **kwargs: [])
    monkeypatch.setattr(checkpoint_io, "load_checkpoint_or_fail",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(aimip_spatial, "grid_with_land_fraction", lambda grid: grid)

    def check_factory(*args, **kwargs):
        assert kwargs["microphysics_scheme"] == "seifert_beheng"
        assert kwargs["seifert_beheng_variant"] == "icon_2mom"
        raise _ConfigReached

    monkeypatch.setattr(aimip_params, "make_aimip_classical_spectral_physics", check_factory)
    with pytest.raises(_ConfigReached):
        mod.main(["--suite", str(_DECK), "--variant", "classical", "--checkpoint", "params.eqx"])
