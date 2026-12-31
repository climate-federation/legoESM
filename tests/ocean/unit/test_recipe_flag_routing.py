"""NEMO-match recipe flag routing: GM/Redi off and the biharmonic / Leith viscosity fields."""

import numpy as np
import pytest

from legoesm.ocean.fidelity.nemo_match_recipe import (
    NEMOMatchMPASRecipeConfig,
    NEMOMatchTripoleRecipeConfig,
    nemo_match_mpas_model_config,
    nemo_match_tripole_model_config,
)


def test_mpas_gm_redi_flag_routing():
    off = nemo_match_mpas_model_config(NEMOMatchMPASRecipeConfig(gm_redi=False))
    assert off.gm_redi is None
    on = nemo_match_mpas_model_config()
    assert on.gm_redi.kappa_GM == 600.0


def test_tripole_gm_redi_flag_routing():
    off = nemo_match_tripole_model_config(NEMOMatchTripoleRecipeConfig(gm_redi=False))
    assert off.gm_redi is None
    on = nemo_match_tripole_model_config()
    assert on.gm_redi.kappa_GM == 600.0


def test_mpas_biharmonic_fields_route_through():
    cfg = nemo_match_mpas_model_config(
        NEMOMatchMPASRecipeConfig(A_h=0.0, B_h=1e10, C_smag=0.1, C_smag_lap=0.0, C_leith=0.0)
    )
    assert cfg.A_h == 0.0
    assert cfg.B_h == 1e10
    assert cfg.C_smag == 0.1
    assert cfg.C_smag_lap == 0.0


def test_tripole_laplacian_fields_route_and_biharmonic_is_refused():
    import pytest

    cfg = nemo_match_tripole_model_config(
        NEMOMatchTripoleRecipeConfig(A_h=0.0, C_smag_lap=0.0)
    )
    assert cfg.lateral_viscosity.A_h == 0.0
    assert cfg.lateral_viscosity.C_smag_lap == 0.0
    for kw in ({"B_h": 1e10}, {"C_smag": 0.1}, {"C_leith": 0.5}):
        with pytest.raises(ValueError, match="tripole recipe"):
            nemo_match_tripole_model_config(NEMOMatchTripoleRecipeConfig(**kw))


def test_recipe_defaults():
    cfg = nemo_match_mpas_model_config()
    assert cfg.A_h == 1e5
    assert cfg.B_h == 0.0
    assert cfg.C_smag == 0.0
    assert cfg.C_smag_lap == 0.33
    assert cfg.C_leith == 0.0

    tripole = nemo_match_tripole_model_config()
    assert tripole.lateral_viscosity.B_h == 0.0
    assert tripole.lateral_viscosity.C_smag == 0.0
    assert tripole.lateral_viscosity.C_smag_lap == 0.33


def test_the_vertical_part_of_redi_is_implicit_where_the_model_can():
    """Tripole and MPAS recipe and the coupled tripole ocean, not without a vertical solve."""
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver

    assert nemo_match_tripole_model_config().gm_redi.implicit_K33
    coupled = CoupledESMDriver._build_tripole_ocean_config(None)
    assert coupled.gm_redi.implicit_K33 and coupled.implicit_vertical_mixing
    assert not nemo_match_tripole_model_config(
        NEMOMatchTripoleRecipeConfig(implicit_vertical_mixing=False)).gm_redi.implicit_K33
    asked = NEMOMatchTripoleRecipeConfig(implicit_vertical_mixing=False, gm_implicit_K33=True)
    assert nemo_match_tripole_model_config(asked).gm_redi.implicit_K33     # the model refuses it
    assert nemo_match_mpas_model_config().gm_redi.implicit_K33
    assert not nemo_match_mpas_model_config(
        NEMOMatchMPASRecipeConfig(gm_implicit_K33=False)).gm_redi.implicit_K33


def _same_but_the_flag(named, default):
    assert not named.gm_redi.implicit_K33 and default.gm_redi.implicit_K33
    assert repr(named) == repr(default._replace(
        gm_redi=default.gm_redi._replace(implicit_K33=False)))


def _old_block(**kw):
    """The blocks the drivers built before #3468, field by field."""
    from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig, VisbeckConfig
    return GMRediConfig(**{**dict(kappa_GM=600.0, kappa_Redi=600.0, S_max=0.005,
                                  visbeck=VisbeckConfig(enabled=False),
                                  slope_scheme="centered"), **kw})


def test_run_omip_keeps_the_explicit_form_when_it_is_named(tmp_path):
    import sys
    from pathlib import Path
    from scripts.run import run_omip as R

    latlon = lambda **kw: R._create_setup(          # noqa: E731
        "latlon", "18x36", 6, 600.0, "none", "II", use_bathymetry=True,
        implicit_vertical_mixing=True, **kw)[2]
    named = latlon(gm_implicit_k33=False)
    _same_but_the_flag(named, latlon())
    assert named.gm_redi == R._DEFAULT_BATHY_GM_REDI
    assert latlon(gm_redi=R._DEFAULT_BATHY_GM_REDI).gm_redi == R._DEFAULT_BATHY_GM_REDI

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "grids"))
    from test_tripole_multifile_mesh import _write_tripole_like_mesh
    _write_tripole_like_mesh(tmp_path / "mesh.nc", 8, 12, dead_north_row=False)
    tripole = lambda **kw: R._create_setup(         # noqa: E731
        "tripole", "eorca1", 3, 1000.0, "none", "II", tripole_mesh=str(tmp_path / "mesh.nc"),
        tripole_fold_convention="(n_lon-i)%n_lon", **kw)[2]
    named = tripole(gm_implicit_k33=False)
    _same_but_the_flag(named, tripole())
    assert named.gm_redi == _old_block()

    solve = "--implicit-vertical-mixing"
    for flags, want in (([], False), ([solve], True), ([solve, "--no-gm-implicit-k33"], False)):
        args = R.parse_args(["--grid", "latlon", *flags])
        assert R.build_config_from_args(args).gm_redi.implicit_K33 is want
    assert R.parse_args([]).gm_implicit_k33 is None


@pytest.mark.parametrize("treguier", [False, True])
def test_run_omip_core2_keeps_the_explicit_form_when_it_is_named(monkeypatch, treguier):
    from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as core
    from legoesm.ocean.physics.lateral_mixing.config import TreguierConfig
    from scripts.run import run_omip, run_omip_core2 as C

    class Built(Exception):
        pass

    def stop(grid, z, config, *a, **k):
        raise Built(config)

    monkeypatch.setattr(core, "LatLonCGridOceanModel", stop)
    monkeypatch.setattr(run_omip, "_create_setup", lambda *a, **k: (
        object(), object(), nemo_match_tripole_model_config(), object(), None))
    mesh = run_omip._parse_resolution("tripole", "eorca1")["mesh_path"]

    def built(**kw):
        with pytest.raises(Built) as e:
            C.build_tripole(5, 6000.0, mesh, gm_treguier=treguier, **kw)
        return e.value.args[0]

    named = built(gm_implicit_k33=False)
    _same_but_the_flag(named, built())
    want = dict(treguier=TreguierConfig(enabled=True, aei0=C._GM_AEI0_DEFAULT,
                                        kappa_min=C._GM_KAPPA_MIN_DEFAULT)) if treguier else {}
    assert named.gm_redi == _old_block(**want)
    with pytest.raises(ValueError, match="would drop it"):
        C.build_tripole(5, 6000.0, mesh, gm_implicit_k33=False, gm_slope_scheme="nemo_iso_lap",
                        gm_slope_positions="nemo_native")

    def seen(*a, **k):
        raise Built(k["gm_implicit_k33"])

    monkeypatch.setattr(run_omip, "_create_setup", seen)
    for flag in (None, True, False):            # None must arrive as None: the default
        with pytest.raises(Built) as e:
            C.build_latlon_bathy(75, 5900.0, "unused.nc", gm_implicit_k33=flag)
        assert e.value.args[0] is flag
    assert C._build_arg_parser().parse_args([]).gm_implicit_k33 is None


def test_the_drivers_hand_the_option_on():
    import ast
    import inspect
    from types import SimpleNamespace
    from legoesm.driver.coupled_config import CoupledConfig
    from scripts.run import run_coupled, run_omip, run_omip_core2

    def handed(module, name, caller):
        found = [{k.arg: ast.unparse(k.value) for k in n.keywords}["gm_implicit_k33"]
                 for n in ast.walk(ast.parse(inspect.getsource(getattr(module, caller))))
                 if isinstance(n, ast.Call) and ast.unparse(n.func) == name]
        assert len(found) == 1
        return found[0]

    for builder in ("build_tripole", "build_latlon_bathy"):
        assert handed(run_omip_core2, builder, "main") == "args.gm_implicit_k33"
    expr = handed(run_omip, "_create_setup", "run_omip_single")
    # The coupled driver collects overrides of its configuration: run that statement itself.
    block = [n for n in ast.walk(ast.parse(inspect.getsource(run_coupled)))
             if isinstance(n, ast.If) and "tripole_gm_implicit_k33" in ast.unparse(n)
             and ast.unparse(n.test) == "args.gm_implicit_k33 is not None"]
    assert len(block) == 1
    for flag in (None, True, False):
        args, overrides = SimpleNamespace(gm_implicit_k33=flag), {}
        assert eval(expr, {"args": args}) is flag
        exec(compile(ast.Module(body=block, type_ignores=[]), "<run_coupled>", "exec"),
             {"args": args, "overrides": overrides})
        assert CoupledConfig(**overrides).tripole_gm_implicit_k33 is (flag is not False)


def test_a_config_file_does_not_undo_the_choice():
    """``omip_latlon_kpp.yaml`` names a GM/Redi block without this field; it replaces the
    builder's block after the option was applied."""
    from scripts.run.run_omip_core2 import yaml_gm_redi_block as merge
    block, on = _old_block(kappa_GM=1000.0), _old_block(implicit_K33=True)
    keys = {"kappa_GM": 1000.0}
    assert merge(keys, block, on, None) == block._replace(implicit_K33=True)
    assert merge(keys, block, _old_block(), False) == block
    named = {**keys, "implicit_K33": False}
    assert merge(named, block, on, None) == merge(named, block, _old_block(), False) == block
    assert merge({"implicit_K33": True}, on, _old_block(), None) == on
    assert merge({}, None, on, None) is None
    for args in ((named, block, on, True), ({}, None, on, False),
                 ({"implicit_K33": True}, on, _old_block(), False)):
        with pytest.raises(ValueError, match="conflicts with --config"):
            merge(*args)


def test_the_coupled_tripole_ocean_keeps_the_explicit_form_when_it_is_named(monkeypatch):
    from types import SimpleNamespace
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver as D
    from scripts.run.run_coupled import build_parser
    assert build_parser().parse_args([]).gm_implicit_k33 is None
    assert build_parser().parse_args(["--no-gm-implicit-k33"]).gm_implicit_k33 is False
    named = D._build_tripole_ocean_config(None, gm_implicit_k33=False)
    _same_but_the_flag(named, D._build_tripole_ocean_config(None))
    assert named.gm_redi == _old_block()

    class Seen(Exception):
        pass

    def seen(flag):
        raise Seen(flag)

    for flag in (True, False):
        cfg = CoupledConfig(tripole_mesh_path="unused.nc", ocean_dt_s=300.0,
                            **({} if flag else dict(tripole_gm_implicit_k33=False)))
        with pytest.raises(Seen) as e:
            D._init_tripole_dynamic_ocean(SimpleNamespace(
                coupled_cfg=cfg, _build_tripole_ocean_config=seen))
        assert e.value.args[0] is flag


@pytest.mark.parametrize("script", ["run_tripole_20yr", "run_comparison_latlon"])
def test_the_overturning_scripts_keep_the_explicit_form_when_it_is_named(
        script, monkeypatch, tmp_path):
    import importlib
    from legoesm.grids.tripole import create_synthetic_tripole
    M = importlib.import_module(f"scripts.run.global_overturning.{script}")

    class Built(Exception):
        pass

    def stop(grid, z, config, *a, **k):
        raise Built(config)

    def sea(grid, cfg):
        shape = np.shape(np.asarray(grid.area))
        return np.full(shape, 4000.0), np.ones(shape)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M, "LatLonCGridOceanModel", stop)
    monkeypatch.setattr(M, "init_ocean_bathymetry", sea)
    if script == "run_tripole_20yr":
        monkeypatch.setattr(M, "create_tripole_grid", lambda *a, **k: create_synthetic_tripole(12, 16))
        argv = []
    else:
        monkeypatch.setattr(M, "OUTPUT_DIR", tmp_path / "out")
        argv = ["--n-lon", "36"]

    def built(*flags):
        monkeypatch.setattr("sys.argv", [script, *argv, *flags])
        with pytest.raises(Built) as e:
            M.main()
        return e.value.args[0]

    _same_but_the_flag(built("--no-gm-implicit-k33"), built())


@pytest.mark.parametrize("solve, flag", [(True, None), (False, None), (True, False)])
def test_the_mpas_ocean_steps_with_the_drivers_defaults(solve, flag):
    from scripts.run import run_omip as R
    grid, z, config, model, _ = R._create_setup(
        "mpas", "ico2", 3, 4000.0, "none", "II", forcing_mode="jra55_do_tropical",
        implicit_vertical_mixing=solve, gm_implicit_k33=flag)
    assert config.gm_redi.implicit_K33 is (flag is not False)
    state = model.step(R._init_rest_state("mpas", grid, z, H_max=4000.0), 300.0)
    assert np.isfinite(np.asarray(state.T.data)).all()


@pytest.mark.parametrize("flags, want", [([], True), (["--no-gm-implicit-k33"], False)])
def test_the_coupled_mpas_ocean_keeps_the_explicit_form_when_it_is_named(flags, want, monkeypatch):
    """From the command line to the block the coupled driver builds its ocean with."""
    import ast
    import inspect
    from types import SimpleNamespace
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver as D
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics import ocean_model_mpas
    from scripts.run import run_coupled
    args = run_coupled.build_parser().parse_args(["--grid", "voronoi", "--ocean", "dynamic", *flags])
    block = [n for n in ast.walk(ast.parse(inspect.getsource(run_coupled)))
             if isinstance(n, ast.If) and "mpas_gm_implicit_k33" in ast.unparse(n)
             and ast.unparse(n.test).startswith("args.gm_implicit_k33 is not None")]
    overrides = {}
    exec(compile(ast.Module(body=block, type_ignores=[]), "<run_coupled>", "exec"),
         {"args": args, "overrides": overrides})

    class Built(Exception):
        pass

    def stop(self, mesh, z_coord, config=None, **k):
        raise Built(config)
    monkeypatch.setattr(ocean_model_mpas.MPASOceanModel, "__init__", stop)
    with pytest.raises(Built) as e:
        D._init_mpas_dynamic_ocean(SimpleNamespace(
            coupled_cfg=CoupledConfig(ocean_dt_s=300.0, **overrides),
            _ocean_grid=create_voronoi_mesh(subdivision_level=1)), 288.0)
    assert e.value.args[0].gm_redi.implicit_K33 is want


def test_the_coupled_mpas_ocean_drops_the_mean_of_its_water_only_when_named(tmp_path):
    """#3438: from the command line to the coupled configuration; refused for other oceans."""
    from scripts.run import run_coupled
    base = ["--grid", "voronoi", "--resolution", "3", "--ocean", "dynamic", "--days", "1",
            "--output", str(tmp_path)]
    for flags, want in ([], False), (["--ocean-normalize-freshwater"], True):
        d = run_coupled.main(base + flags, build_only=True)
        assert d.coupled_cfg.mpas_normalize_freshwater is want
    with pytest.raises(SystemExit, match="MPAS dynamic ocean only"):
        run_coupled.main(["--ocean", "slab", "--ocean-normalize-freshwater", "--days", "1",
                          "--output", str(tmp_path)], build_only=True)


@pytest.mark.parametrize("saved, flags, want", [
    (None, [], True), (None, ["--no-gm-implicit-k33"], False),
    ({}, [], False), ({"gm_implicit_k33": True}, [], True), ({}, ["--gm-implicit-k33"], True)])
def test_the_mpas_comparison_keeps_the_form_of_its_config_file(saved, flags, want, monkeypatch, tmp_path):
    """A file written before the option existed is a run with the explicit form."""
    import json
    from scripts.run.global_overturning import run_comparison_mpas as M

    class Built(Exception):
        pass

    def stop(mesh, z, config, *a, **k):
        raise Built(config)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M, "MPASOceanModel", stop)
    monkeypatch.setattr(M, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(M, "SUBDIVISION", 1)
    monkeypatch.setattr(M, "load_bathymetry_mpas",
                        lambda mesh, cfg: (np.full(mesh.nCells, 4000.0), np.ones(mesh.nCells)))
    if saved is not None:
        (tmp_path / "c.json").write_text(json.dumps(saved))
        flags = [*flags, "--from-config", "c.json"]
    monkeypatch.setattr("sys.argv", ["x", *flags])
    with pytest.raises(Built) as e:
        M.main()
    assert e.value.args[0].gm_redi.implicit_K33 is want


def test_mpas_create_setup_routes_flags():
    from scripts.run import run_omip as R

    _, _, config, _, kind = R._create_setup(
        grid_type="mpas", resolution="ico2", nlev=3, H_max=4000.0,
        physics_preset="none", water_type="jerlov_1", forcing_mode="restoring",
        A_h_override=0.0, B_h_override=1e10, C_smag=0.3, C_smag_lap=0.0,
        no_gm_redi=True,
    )
    assert kind == "mpas"
    assert config.A_h == 0.0
    assert config.B_h == 1e10
    assert config.C_smag == 0.3
    assert config.C_smag_lap == 0.0
    assert config.gm_redi is None

    _, _, dflt, _, _ = R._create_setup(
        grid_type="mpas", resolution="ico2", nlev=3, H_max=4000.0,
        physics_preset="none", water_type="jerlov_1", forcing_mode="restoring",
    )
    assert dflt.A_h == 1e5
    assert dflt.C_smag_lap == 0.33
    assert dflt.gm_redi is not None


def test_tripole_refuses_biharmonic_flags(tmp_path):
    import sys
    from pathlib import Path

    from scripts.run import run_omip as R

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "grids"))
    from test_tripole_multifile_mesh import _write_tripole_like_mesh

    mesh = tmp_path / "mesh.nc"
    _write_tripole_like_mesh(mesh, 8, 12, dead_north_row=False)
    common = dict(tripole_mesh=str(mesh), tripole_fold_convention="(n_lon-i)%n_lon")

    with pytest.raises(ValueError, match="tripole recipe"):
        R._create_setup("tripole", "eorca1", 3, 1000.0, "none", "type1",
                        B_h_override=1e9, **common)

    _, _, config, _, _ = R._create_setup("tripole", "eorca1", 3, 1000.0, "none", "type1",
                                         no_gm_redi=True, **common)
    assert config.gm_redi is None


def test_fesom2_bottom_drag_law_reaches_both_lanes(tmp_path):
    """--bottom-drag-scheme nemo_quadratic --bottom-drag-cd0 0.0025 --bottom-drag-ke0 0
    (FESOM2's C_d, parity batch 2) is applied by _apply_drag_iwm_overrides on the
    MPAS and tripole lanes and consumed by their drag dispatch (nemo_quadratic
    -> cd = cd0)."""
    import argparse
    import inspect
    import sys
    from pathlib import Path

    from scripts.run import run_omip as R
    from legoesm.ocean.dynamics import ocean_pe_mpas, ocean_pe_latlon_cgrid

    args = argparse.Namespace(bottom_drag_scheme="nemo_quadratic", bottom_drag_cd0=0.0025,
                              bottom_drag_cdmax=0.1, bottom_drag_z0=3.0e-3, bottom_drag_ke0=0.0,
                              barotropic_wide_halo=False, iwm=False, ddm=False)
    grid, z, config, model, _ = R._create_setup(
        grid_type="mpas", resolution="ico2", nlev=3, H_max=4000.0,
        physics_preset="none", water_type="II", forcing_mode="jra55_do_tropical")
    assert config.bottom_drag_scheme == "legacy"
    cfg2, model2 = R._apply_drag_iwm_overrides(args, "mpas", grid, z, config, model)
    assert (cfg2.bottom_drag_scheme, cfg2.bottom_drag_cd0, cfg2.bottom_drag_ke0) == ("nemo_quadratic", 0.0025, 0.0)
    assert model2 is not model and model2.config.bottom_drag_scheme == "nemo_quadratic"
    src = inspect.getsource(ocean_pe_mpas)
    assert 'validate_bottom_drag_scheme(\n        str(getattr(config, "bottom_drag_scheme", "legacy")))' in src

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "grids"))
    from test_tripole_multifile_mesh import _write_tripole_like_mesh
    mesh = tmp_path / "mesh.nc"
    _write_tripole_like_mesh(mesh, 8, 12, dead_north_row=False)
    grid, z, config, model, _ = R._create_setup(
        "tripole", "eorca1", 3, 1000.0, "none", "II", forcing_mode="jra55_do_tropical",
        tripole_mesh=str(mesh), tripole_fold_convention="(n_lon-i)%n_lon")
    cfg2, _ = R._apply_drag_iwm_overrides(args, "tripole", grid, z, config, model)
    bd = cfg2.bottom_drag
    assert (bd.bottom_drag_scheme, bd.bottom_drag_cd0, bd.bottom_drag_ke0) == ("nemo_quadratic", 0.0025, 0.0)
    src = inspect.getsource(ocean_pe_latlon_cgrid)
    assert 'str(getattr(config.bottom_drag, "bottom_drag_scheme", "legacy")))' in src
