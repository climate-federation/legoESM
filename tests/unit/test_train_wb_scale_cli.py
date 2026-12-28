"""Arg-parse + config tests for the WB scale-training entry (JAX-free, login-safe)."""
import importlib.util
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_ENTRY = _ROOT / "scripts" / "run" / "train_weatherbench_scale.py"
_spec = importlib.util.spec_from_file_location("train_wb_scale", _ENTRY)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)          # top-level must NOT import jax


def test_argparse_roundtrip():
    cfg = mod.build_scale_config_from_args(
        ["--mode", "neural_gcm", "--resolution", "0.7", "--epochs", "20",
         "--multi-step-hours", "6,12", "--eval-wb2"])
    assert cfg.mode == "neural_gcm"
    assert cfg.resolution_deg == 0.7
    assert cfg.n_epochs == 20
    assert cfg.multi_step_hours == (6, 12)
    assert cfg.eval_wb2 is True


def test_argparse_defaults_and_all_modes():
    cfg = mod.build_scale_config_from_args([])
    # --resolution defaults to None (#817 papercut fix): the grid comes from
    # the YAML; the value is derived for logging and an explicit mismatch is a
    # hard error (see test_resolution_yaml_check below).
    assert cfg.mode == "neural_gcm" and cfg.resolution_deg is None and cfg.grad_accum == 1
    assert cfg.training_core == "latlon"   # default core: byte-unchanged path
    for m in ("physics", "neural_gcm", "sfno_full"):
        assert mod.build_scale_config_from_args(["--mode", m]).mode == m


def test_only_multirank_sfno_full_averages_gradients_with_xla():
    assert mod._grad_reduce_for("sfno_full", 4) == "xla"
    assert mod._grad_reduce_for("sfno_full", 1) == "mpi"
    for mode in ("physics", "neural_gcm"):
        assert mod._grad_reduce_for(mode, 4) == "mpi"


def test_xla_rank_takes_the_gpu_at_its_node_local_index():
    """NCCL needs every rank to see all GPUs of its node (job 28900184:
    'invalid device ordinal' under a per-task binding), so each rank uses the
    GPU at SLURM_LOCALID and a rank that cannot see it is refused."""
    env = {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}
    for local in range(4):
        assert mod._xla_rank_device_ids({**env, "SLURM_LOCALID": str(local)}) == [local]
    # Per-task binding (one visible GPU): refused, naming the launcher flag.
    with pytest.raises(SystemExit, match="--gpu-bind=none"):
        mod._xla_rank_device_ids({"CUDA_VISIBLE_DEVICES": "2", "SLURM_LOCALID": "2"})
    # No GPU list (CPU runs): unchanged.
    assert mod._xla_rank_device_ids({}) == [0]
    assert mod._xla_rank_device_ids({"CUDA_VISIBLE_DEVICES": ""}) == [0]
    # main() hands that id to the join, and the launcher unbinds only sfno_full.
    import inspect
    from pathlib import Path
    assert "_init_distributed(_n, _xla_rank_device_ids(_os.environ))" in inspect.getsource(mod.main)
    slurm = (Path(mod.__file__).parents[1] / "cluster/levante/train_wb.slurm").read_text()
    assert '--gpu-bind="$GPU_BIND"' in slurm
    pick = slurm[slurm.index("GPU_BIND=map_gpu:0,1,2,3"):slurm.index("# shellcheck")]
    import subprocess
    for wb_mode, ntasks, want in (("sfno_full", "4", "none"),
                                  ("sfno_full", "1", "map_gpu:0,1,2,3"),
                                  ("neural_gcm", "4", "map_gpu:0,1,2,3"),
                                  ("physics", "32", "map_gpu:0,1,2,3")):
        got = subprocess.run(
            ["bash", "-c", pick + '\necho "$GPU_BIND"'], text=True,
            capture_output=True, env={"WB_MODE": wb_mode, "SLURM_NTASKS": ntasks})
        assert got.stdout.strip() == want, (wb_mode, ntasks, got)


def test_argparse_rejects_bad_mode():
    with pytest.raises(SystemExit):
        mod.build_scale_config_from_args(["--mode", "bogus"])
    # The dycore-SFNO mode was removed (user 2026-11-06).
    with pytest.raises(SystemExit):
        mod.build_scale_config_from_args(["--mode", "sfno"])


def test_argparse_training_core_roundtrip_and_rejects_bad():
    """#817: --training-core selects the spectral (semi-implicit) training
    core; unknown values are rejected by argparse choices."""
    for core in ("latlon", "spectral"):
        cfg = mod.build_scale_config_from_args(["--training-core", core])
        assert cfg.training_core == core
    with pytest.raises(SystemExit):
        mod.build_scale_config_from_args(["--training-core", "bogus"])


def test_resolution_yaml_check():
    """#817 papercut: --resolution must MATCH the YAML grid or hard-error —
    the old flag silently logged one resolution while training at another."""
    yml = {"n_lat": 256, "n_lon": 512}
    # None (default) -> derived from the YAML.
    cfg = mod.build_scale_config_from_args([])
    assert abs(mod._check_resolution_matches_yaml(cfg, yml) - 180.0 / 256) < 1e-9
    # Matching explicit value passes.
    cfg = mod.build_scale_config_from_args(["--resolution", "0.703125"])
    assert mod._check_resolution_matches_yaml(cfg, yml) == 0.703125
    # Mismatch (2.8 deg vs a 0.7 deg YAML) -> SystemExit, not a silent no-op.
    cfg = mod.build_scale_config_from_args(["--resolution", "2.8"])
    with pytest.raises(SystemExit, match="does not match the YAML"):
        mod._check_resolution_matches_yaml(cfg, yml)


def test_config_yaml_loads():
    y = yaml.safe_load(open(_ROOT / "config" / "wb" / "scale" / "train_07deg.yaml"))
    assert y["grid"] == "latlon" and y["dt"] > 0
    assert {"w_T", "multi_step_hours"} <= set(y["loss"])
    assert y["loss"]["w_spec_crps_T"] == 0.0            # spectral-CRPS off at scale
    assert y["train_years"] and y["eval_years"] == [2020]


def test_n_days_cli_roundtrip_and_reject():
    """#1047 ask a: --n-days sets the training-window length; default None."""
    assert mod.build_scale_config_from_args([]).n_days is None
    assert mod.build_scale_config_from_args(["--n-days", "60"]).n_days == 60
    with pytest.raises(SystemExit, match="--n-days must be >= 1"):
        mod.build_scale_config_from_args(["--n-days", "0"])


def test_resolve_n_days_precedence():
    """CLI cfg.n_days > YAML n_training_days > 3; --smoke forces 1 (#1047)."""
    from legoesm.training.scale_build import _resolve_n_days

    base = mod.build_scale_config_from_args([])          # n_days=None, smoke=False
    assert _resolve_n_days(base, {}) == 3                # historical default
    assert _resolve_n_days(base, {"n_training_days": 60}) == 60   # YAML wins over 3
    cli = mod.build_scale_config_from_args(["--n-days", "10"])
    assert _resolve_n_days(cli, {"n_training_days": 60}) == 10    # CLI wins over YAML
    assert _resolve_n_days(base._replace(smoke=True), {"n_training_days": 60}) == 1
    with pytest.raises(ValueError, match="must be >= 1"):
        _resolve_n_days(base, {"n_training_days": 0})


def test_rollout_hours_matches_first_lead():
    """The training rollout horizon = the FIRST multi_step_hours lead — the same
    lead load_era5_samples uses to pick the target, so pred and target stay at
    the same forecast time (the old hardwired single_day_rollout scored a 24 h
    forecast against a 6 h target)."""
    from legoesm.training.scale_build import rollout_hours

    cfg = mod.build_scale_config_from_args(["--multi-step-hours", "12,24"])
    assert rollout_hours(cfg, {}) == 12.0
    # CLI default (6,12) -> 6 h
    cfg = mod.build_scale_config_from_args([])
    assert rollout_hours(cfg, {}) == 6.0
    # no CLI leads -> YAML loss.multi_step_hours wins; nothing at all -> 6 h
    cfg = cfg._replace(multi_step_hours=())
    assert rollout_hours(cfg, {"loss": {"multi_step_hours": [12, 24]}}) == 12.0
    assert rollout_hours(cfg, {}) == 6.0


def test_rrtmgp_cache_is_warmed_before_the_traced_loss():
    """The classical arm builds RRTMGP inside ``make_run_seg``, and ``loss_fn``
    calls that under ``eqx.filter_value_and_grad``.  With a cold optics cache
    the NetCDF gas-optics load then runs against Equinox tracers and the job
    dies with TracerArrayConversionError (job 26905933, six minutes of ERA5
    loading wasted first).  The entry point must therefore build the segment
    once with CONCRETE params, before the training loop.

    Inspects ``_main``, which HOLDS the body; the public ``main`` is a
    three-line wrapper that only applies the MPI-abort guard.
    """
    import ast

    tree = ast.parse(_ENTRY.read_text())
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_main")

    # It must be a bare statement in main's OWN body: a call nested in an inner
    # def is the traced one this guards against, and one wrapped in ``if
    # cfg.mode == ...`` or a swallowing ``try`` leaves the classical arm exactly
    # as broken as before (codex).
    warm = [stmt.value for stmt in main.body
            if isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "make_run_seg"]
    assert warm, ("_main() must call make_run_seg(...) as an unconditional "
                  "top-level statement — it warms the RRTMGP optics-table "
                  "cache outside the trace")
    assert any(isinstance(a, ast.Name) and a.id == "params"
               for call in warm for a in call.args), (
        "the warm-up must pass the concrete params pytree, not a placeholder")

    # ... and before the ERA5 load, so a broken physics config fails in seconds
    # rather than after minutes of data loading.
    era5 = [n.lineno for n in ast.walk(main)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "load_era5_samples"]
    assert era5, "ERA5 loader call not found — did main() get restructured?"
    assert min(c.lineno for c in warm) < min(era5), (
        "the warm-up must run BEFORE the ERA5 load, not after it")


def _guard():
    """The #1464 surface-stress guard, from the module it now lives in.

    It moved out of this driver into ``legoesm.training.scale_build`` because
    guarding one driver left the EVALUATION driver free to build the same
    unequalised arm and write a scorecard from it: both go through
    ``build_mode_components``, so that is where the check belongs.
    """
    from legoesm.training.scale_build import check_surface_drag_confound
    return check_surface_drag_confound


def _confounded_yaml(**extra):
    neural = {"surface_drag_confounded": "core_does_not_read_the_key"}
    neural.update(extra)
    return {"neural_gcm": neural, "classical": {"turbulence": "louis"}}


def test_the_spectral_core_refuses_a_config_that_declares_the_key_unread():
    """#1464: that declaration is a property of the CORE, not of the file.

    The lat-lon core never reads ``neural_gcm.surface_drag``; the spectral one
    does. Running a config that declares the key unread on the spectral core
    would hand the learned arm no surface stress while the classical arm it is
    scored against carries Louis -- the confound, wearing the label that says
    it is not there."""
    with pytest.raises(SystemExit) as e:
        _guard()(_confounded_yaml(), "neural_gcm", "spectral")
    assert "surface_drag" in str(e.value)


def test_the_latlon_core_accepts_the_same_config():
    """On the core the declaration is about, it is simply true."""
    assert _guard()(_confounded_yaml(), "neural_gcm", "latlon") is None


def test_asking_for_the_drag_clears_the_refusal():
    """A config that enables the drag is equalised, whatever it declares."""
    assert _guard()(
        _confounded_yaml(surface_drag=True, surface_drag_scheme="louis"),
        "neural_gcm", "spectral") is None


def test_the_guard_is_reached_through_the_builder_not_just_the_trainer():
    """The trainer is not the only door.

    ``run_weatherbench_eval`` builds the same components and writes a
    scorecard; a guard installed in the training entry point alone is walked
    straight past by it.  Both call ``build_mode_components``, so assert the
    check happens THERE."""
    import ast
    import inspect

    from legoesm.training import scale_build

    src = inspect.getsource(scale_build.build_mode_components)
    called = {n.func.id for n in ast.walk(ast.parse(src.lstrip()))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "check_surface_drag_confound" in called, (
        "build_mode_components does not run the surface-stress guard, so any "
        "entry point that is not the trainer builds an unequalised learned "
        "arm without a word (#1464)")


def test_a_campaign_the_builder_cannot_equalise_is_named_not_waved_through():
    """The second declaration had no runtime consequence at all.

    ``builder_refuses_classical_scheme`` is legitimate -- the drag builder
    genuinely cannot reproduce a prognostic scheme -- but the run still
    produces a table whose arms differ by a momentum sink.  Silence there
    reads as an equalised comparison."""
    yml = {"neural_gcm": {
               "surface_drag_confounded": "builder_refuses_classical_scheme"},
           "classical": {"turbulence": "clubb"}}
    note = _guard()(yml, "neural_gcm", "spectral")
    assert note and "clubb" in note and "surface stress" in note, note
    # and it is silent once the arms ARE equalised
    yml["neural_gcm"]["surface_drag"] = True
    assert _guard()(yml, "neural_gcm", "spectral") is None


def test_the_scorecard_records_the_confound_beside_the_numbers():
    """A log line is not a record; the file the plots read has to carry it."""
    import ast
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "scripts" /
           "validate" / "run_weatherbench_eval.py").read_text()
    keys = {n.value for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "surface_drag_confound" in keys, (
        "the scorecard meta block does not record whether the learned arm "
        "carried a surface stress, so a confounded table is indistinguishable "
        "from an equalised one once the log scrolls away")


def _entry_ast():
    import ast
    return ast.parse(_ENTRY.read_text())


def test_the_entrypoint_aborts_the_whole_job_when_one_rank_dies():
    """Under MPI a rank that raises anywhere -- data load, the reachability
    probe, the training loop -- must MPI_Abort, or its peers block forever in
    the next collective.  ``main`` exists only to apply that guard."""
    import ast

    tree = _entry_ast()
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    def _is_guard(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "mpi_abort_on_uncaught"
                and any(isinstance(a, ast.Name) and a.id == "_main"
                        for a in node.args))

    # The guarded wrapper must be CALLED, not merely built: an unused
    # ``mpi_abort_on_uncaught(_main)`` guards nothing.
    invoked = [n for n in ast.walk(main)
               if isinstance(n, ast.Call) and _is_guard(n.func)]
    assert invoked, "main() must CALL mpi_abort_on_uncaught(_main)(...)"


def test_every_mode_passes_the_gradient_access_gate_before_training():
    """User rule 2026-11-05: parameter access is checked before ANY training,
    in every mode, and the old silent zero-gradient freeze is gone (a dead
    parameter now aborts).  The gate runs at the top of EVERY curriculum
    stage's loop body (unconditionally, before that stage trains), and no
    top-level ``return`` of ``_main`` precedes the stage loop except the
    --gate-only exit, which runs the gate first."""
    import ast

    tree = _entry_ast()
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_main")

    def calls(node, name):
        return [n for n in ast.walk(node) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == name]

    def _returns_outside_defs(node):
        # A ``return`` of _main itself, not one inside a nested function.
        todo = list(ast.iter_child_nodes(node))
        while todo:
            n = todo.pop()
            if isinstance(n, ast.Return):
                return True
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                todo.extend(ast.iter_child_nodes(n))
        return False
    assert not calls(main, "freeze_unreachable"), "the measured freeze must be gone"
    gate_def = [n for n in main.body if isinstance(n, ast.FunctionDef)
                and n.name == "_gate_from"]
    assert len(gate_def) == 1 and len(calls(gate_def[0], "gradient_access_gate")) == 1
    assert len(calls(main, "gradient_access_gate")) == 1
    loops = [n for n in main.body if isinstance(n, ast.For)
             and calls(n, "mpi_data_parallel_training_loop")]
    assert len(loops) == 1, "one top-level stage loop"
    body = loops[0].body
    i_gate = [i for i, st in enumerate(body) if isinstance(st, ast.Expr)
              and calls(st, "_gate_from")]
    i_train = [i for i, st in enumerate(body) if calls(st, "mpi_data_parallel_training_loop")]
    assert i_gate and i_train and i_gate[0] < i_train[0], (
        "each stage must call _gate_from unconditionally before it trains")
    i_loop = main.body.index(loops[0])
    # The ONLY permitted exit before the stage loop: ``if cfg.gate_only:``,
    # whose body runs the gate (in a loop over stages) before returning.
    for st in main.body[:i_loop]:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue   # a nested function's return is not _main's
        if not (isinstance(st, ast.Return) or _returns_outside_defs(st)):
            continue
        is_gate_only = (isinstance(st, ast.If)
                        and ast.unparse(st.test) == "cfg.gate_only")
        assert is_gate_only, ("a return before the stage loop skips the gate: "
                              + ast.unparse(st)[:120])
        first = st.body[0]
        assert isinstance(first, ast.For) and calls(first, "_gate_from"), (
            "the --gate-only exit must start by gating every stage")
        assert not st.orelse


def test_the_epoch_checkpoint_carries_the_frozen_parameters():
    """A frozen leaf lives in ``static``; a checkpoint written from the
    trainable half alone would silently drop 100+ parameters."""
    import ast

    tree = _entry_ast()
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_main")
    writes = [n for n in ast.walk(main)
              if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute)
              and n.func.attr == "tree_serialise_leaves"]
    assert writes, "_main() must write an epoch checkpoint"
    # Both halves must be named: the CURRENT trainable leaves the loop handed
    # back (serialising the stale outer `arr` would write epoch-0 values) and
    # the frozen half. The call sits inside the atomic-write lambda, so look
    # through the whole write expression rather than at its direct arguments.
    combines = [c for w in writes for c in ast.walk(w)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute)
                and c.func.attr == "combine"
                and [x.id for x in c.args
                     if isinstance(x, ast.Name)] == ["cur_arr", "_static_h"]]
    assert combines, ("the checkpoint must serialise "
                      "eqx.combine(cur_arr, _static_h)")
    # ``_static_h`` must BE the frozen half (a host copy of it under column
    # sharding, the object itself otherwise).
    src = ast.unparse(main)
    assert ("_static_h = static if column_mesh is None "
            "else jax.device_get(static)") in src


def test_the_frozen_parameters_are_re_measured_after_training():
    """The freeze is decided on the untrained model; the run must say which
    frozen parameters became reachable once the live ones moved."""
    import ast

    tree = _entry_ast()
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_main")
    loop = [n.lineno for n in ast.walk(main)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "mpi_data_parallel_training_loop"]
    remeasure = [n.lineno for n in ast.walk(main)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "measure_leaf_reachability"]
    assert loop and remeasure, "_main() must train and then re-measure"
    assert max(remeasure) > max(loop), (
        "the re-measurement must run AFTER the training loop -- on the trained "
        "parameters, not the initial ones")


def test_resume_restores_the_optimizer_state_not_just_the_parameters():
    """AdamW's moments and the warmup-cosine step live in the optimizer state.
    Restoring parameters alone is a cold restart wearing a resumed run's name,
    and nothing in the log would say so."""
    import ast

    tree = _entry_ast()
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_main")
    reads = [n for n in ast.walk(main)
             if isinstance(n, ast.Call)
             and getattr(n.func, "attr", getattr(n.func, "id", None))
             in ("tree_deserialise_leaves", "deserialise_knob_aware")]
    assert len(reads) >= 2, (
        "resume must deserialise BOTH the parameters and the optimizer state; "
        f"found {len(reads)} deserialise call(s)")
    # One of them must be fed the optimizer-state path (index 1 of the triple).
    opt = [r for r in reads
           if any(isinstance(sub, ast.Subscript)
                  and isinstance(sub.slice, ast.Constant) and sub.slice.value == 1
                  for a in r.args for sub in ast.walk(a))]
    assert opt, "no deserialise call reads the .opt.eqx path"


def test_every_epoch_writes_all_three_checkpoint_files():
    """Parameters, optimizer state and the frozen-leaf list. Any one missing
    makes the other two unresumable, and the resume path refuses rather than
    silently restarting cold."""
    import ast

    tree = _entry_ast()
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_main")
    on_epoch = next(n for n in ast.walk(main)
                    if isinstance(n, ast.FunctionDef) and n.name == "on_epoch")
    calls = [n for n in ast.walk(on_epoch)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id in ("_atomic_write", "_write_weights")]
    line = {getattr(n.args[0], "id", None): n.lineno for n in calls}
    # _write_weights: the payload with its records, atomic (test_wb_ema.py)
    assert {n.args[0].id for n in calls if n.func.id == "_write_weights"} == {
        "ppath", "_epath"}
    assert {"ppath", "opath", "fpath"} <= set(line), (
        f"on_epoch must write parameters, optimizer state and the frozen list "
        f"atomically; found {sorted(line)}")
    # The EMA weights (deck ema_decay) are written before the manifest, the
    # completion marker, so a complete epoch of an EMA run always has them.
    assert max(line["ppath"], line["opath"], line["_epath"]) < line["fpath"]


def test_yaml_training_keys_resolved():
    """2026-08-23: YAML lr/optimizer were silently inert — the v2 campaign
    asked for lr 1.5e-3 and trained at the CLI default 3e-4 (manifest proof).
    CLI wins when given; YAML wins over the historical defaults."""
    yml = {"lr": 1.5e-3, "optimizer": "muon",
           "weight_decay": 2.0e-5, "grad_clip_norm": 0.5}
    cfg = mod.build_scale_config_from_args([])
    assert cfg.lr is None and cfg.optimizer is None   # CLI silent
    cfg2, wd, clip = mod._resolve_training_keys(cfg, yml)
    assert cfg2.lr == 1.5e-3 and cfg2.optimizer == "muon"
    assert wd == 2.0e-5 and clip == 0.5
    # CLI overrides YAML.
    cfg = mod.build_scale_config_from_args(["--lr", "7e-4", "--optimizer", "adam"])
    cfg2, _, _ = mod._resolve_training_keys(cfg, yml)
    assert cfg2.lr == 7e-4 and cfg2.optimizer == "adam"
    # Neither given -> historical defaults.
    cfg2, wd, clip = mod._resolve_training_keys(
        mod.build_scale_config_from_args([]), {})
    assert cfg2.lr == 3.0e-4 and cfg2.optimizer == "adamw"
    assert wd is None and clip is None                # caller uses TrainingConfig


def test_deck_validation_windows_are_read_by_the_trainer():
    """2026-11-06: the deck's n_val_windows was honoured only through the
    campaign script, so NGCM v9 (launched directly) trained unscored.  The
    trainer reads it itself; the CLI still wins; negative is refused."""
    cfg = mod.build_scale_config_from_args([])
    assert cfg.n_val_windows is None                  # CLI silent
    cfg2, _, _ = mod._resolve_training_keys(cfg, {"n_val_windows": 24})
    assert cfg2.n_val_windows == 24
    cfg2, _, _ = mod._resolve_training_keys(cfg, {})
    assert cfg2.n_val_windows == 0
    cfg2, _, _ = mod._resolve_training_keys(
        mod.build_scale_config_from_args(["--val-windows", "3"]),
        {"n_val_windows": 24})
    assert cfg2.n_val_windows == 3
    with pytest.raises(SystemExit, match="n_val_windows"):
        mod._resolve_training_keys(cfg, {"n_val_windows": -1})


def test_yaml_grad_accum_is_a_hard_error():
    """grad_accum has no implementation here; a value other than 1 must
    refuse to run rather than be silently ignored."""
    cfg = mod.build_scale_config_from_args([])
    with pytest.raises(SystemExit, match="grad.accum"):
        mod._resolve_training_keys(cfg, {"grad_accum": 4})
    with pytest.raises(SystemExit, match="grad.accum"):
        mod._resolve_training_keys(
            mod.build_scale_config_from_args(["--grad-accum", "2"]), {})


def test_yaml_null_training_keys_fall_back():
    """`lr:` with no value parses as None; it must fall back, not crash or
    become the string "None" (GLM diff-review finding)."""
    cfg = mod.build_scale_config_from_args([])
    cfg2, wd, clip = mod._resolve_training_keys(
        cfg, {"lr": None, "optimizer": None, "n_epochs": None,
              "grad_accum": None, "weight_decay": None,
              "grad_clip_norm": None})
    assert cfg2.lr == mod._DEFAULT_LR
    assert cfg2.optimizer == mod._DEFAULT_OPTIMIZER
    assert cfg2.n_epochs == mod._DEFAULT_N_EPOCHS
    assert wd is None and clip is None


def test_cli_grad_accum_hard_errors_even_with_yaml_1():
    """codex P1: --grad-accum 2 with YAML grad_accum: 1 must NOT silently
    proceed as 1 — both sources hard-error on != 1."""
    with pytest.raises(SystemExit, match="grad.accum"):
        mod._resolve_training_keys(
            mod.build_scale_config_from_args(["--grad-accum", "2"]),
            {"grad_accum": 1})


def test_yaml_non_integral_epochs_rejected():
    """codex P2: n_epochs: 1.9 must not silently truncate to one epoch."""
    cfg = mod.build_scale_config_from_args([])
    with pytest.raises(SystemExit, match="not an integer"):
        mod._resolve_training_keys(cfg, {"n_epochs": 1.9})
    with pytest.raises(SystemExit, match="not an integer"):
        mod._resolve_training_keys(cfg, {"n_epochs": True})
    cfg2, _, _ = mod._resolve_training_keys(cfg, {"n_epochs": 12.0})
    assert cfg2.n_epochs == 12


def test_warmup_steps_cli_roundtrip_and_deck_default():
    """--warmup-steps lets one campaign arm depart from a shared deck.

    The flux A/B trained both arms at a warmup the deck did not carry; editing
    the deck instead would have moved the column-MLP and SFNO arms, which read
    the same file.
    """
    assert mod.build_scale_config_from_args([]).warmup_steps is None
    assert mod.build_scale_config_from_args(
        ["--warmup-steps", "200"]).warmup_steps == 200


def test_a_link_that_changes_the_warmup_refuses_the_previous_state():
    """Two links of one chain that disagree must not share optimizer state.

    The resolved warmup is part of the resume fingerprint, so an arm whose
    launcher passes a different --warmup-steps cannot silently continue on
    Adam moments built for another schedule.  This is the invariant the
    launcher's "every link passes the same values" note depends on.
    """
    cfg = mod.build_scale_config_from_args(
        ["--mode", "physics", "--training-core", "spectral", "--epochs", "4",
         "--lr", "1.5e-3", "--optimizer", "adamw"])
    yml = {"n_lat": 96, "n_lon": 192, "nlev": 32, "warmup_steps": 500}
    deck = mod._run_fingerprint(cfg, yml, 500, 12, 240, 1)
    override = mod._run_fingerprint(cfg, yml, 200, 12, 240, 1)
    assert deck["warmup_steps"] == 500 and override["warmup_steps"] == 200
    assert deck != override
    # ...and nothing else moved: the deck content is identical, so a chain
    # that keeps its values keeps its state.
    assert deck["config_sha256"] == override["config_sha256"]
    assert mod._run_fingerprint(cfg, yml, 500, 12, 240, 1) == deck


def test_only_the_first_argument_selects_the_signature_query():
    """A value that merely EQUALS the query token must not skip training.

    The pre-parser scanned every argument, so a wrapper whose CONFIG or OUT
    held this token printed a signature and exited 0 having trained nothing —
    and an afterany chain then repeated that no-op for every link.
    """
    tok = "--print-latest-complete"
    with pytest.raises(SystemExit) as e:
        # The token sits where CONFIG's value goes, with a following argument
        # for the old code to mistake for a directory. Reaching argparse's
        # rejection of the bad mode proves the pre-parser declined to claim
        # this invocation; the old scan printed a signature and returned 0.
        mod.main(["--config", tok, "--mode", "bogus"])
    assert e.value.code != 0


def test_probe_progress_round_trip_is_fingerprint_gated(tmp_path):
    import json

    import numpy as np

    fp = {"a": 1}
    samples = [np.arange(4.0), np.ones(3)]
    content = mod._sample_fingerprint(samples)
    (tmp_path / "probe_progress.json").write_text(json.dumps({
        "schema": mod._MANIFEST_SCHEMA, "fingerprint": fp, "n_done": 7,
        "absmax": [0.0, float("inf"), 2.5], "n_used": 6,
        **mod._content_payload(content)}))
    got = mod._read_probe_progress(str(tmp_path), fp, content)
    assert got[0] == 7 and got[2] == 6 and got[1][1] == float("inf")
    assert mod._read_probe_progress(str(tmp_path), {"a": 2}, content) is None
    assert mod._read_probe_progress(str(tmp_path / "missing"), fp,
                                    content) is None
    # Same count and shapes, different values: the config fingerprint cannot
    # see this, the content gate must.
    other = mod._sample_fingerprint([np.arange(4.0) + 1.0, np.ones(3)])
    assert other[0] == content[0]
    assert mod._read_probe_progress(str(tmp_path), fp, other) is None
    swapped = mod._sample_fingerprint([np.arange(4.0)[::-1].copy(), np.ones(3)])
    assert mod._read_probe_progress(str(tmp_path), fp, swapped) is None
    # Equal sum and position-weighted sum, different magnitudes (codex r2).
    a = mod._sample_fingerprint([np.asarray([1.0, -1.0, 1.0])])
    b = mod._sample_fingerprint([np.asarray([2.0, -3.0, 2.0])])
    assert np.allclose(a[1][:, :2], b[1][:, :2])
    assert not mod._content_matches(mod._content_payload(a), b)
    # Equal sum, position-weighted sum AND magnitude sum (codex r3).
    a = mod._sample_fingerprint([np.asarray([1.0, 2.0, 3.0])])
    b = mod._sample_fingerprint([np.asarray([2.0, 0.0, 4.0])])
    assert np.allclose(a[1][:, :3], b[1][:, :3]) and a[0] == b[0]
    assert not mod._content_matches(mod._content_payload(a), b)


def test_adjoint_window_and_probe_scenes_flags():
    cfg = mod.build_scale_config_from_args(["--adjoint-steps", "3", "--probe-scenes", "48"])
    assert (cfg.adjoint_steps, cfg.probe_scenes) == (3, 48)
    base = mod.build_scale_config_from_args([])
    assert (base.adjoint_steps, base.probe_scenes) == (0, None)
    for bad in (["--adjoint-steps", "-1"], ["--probe-scenes", "0"]):
        with pytest.raises(SystemExit):
            mod.build_scale_config_from_args(bad)
    yml = {"n_lat": 96, "n_lon": 192, "nlev": 32}
    common = ["--mode", "physics", "--epochs", "1", "--lr", "1e-3", "--optimizer", "adamw"]
    base = mod.build_scale_config_from_args(common)
    cfg = mod.build_scale_config_from_args(
        common + ["--adjoint-steps", "3", "--probe-scenes", "48"])
    fp_base = mod._run_fingerprint(base, yml, 200, 12, 240, 1)
    assert "adjoint_steps" not in fp_base and "probe_scenes" not in fp_base
    fp = mod._run_fingerprint(cfg, yml, 200, 12, 240, 1)
    assert fp["adjoint_steps"] == 3 and fp["probe_scenes"] == 48


def test_validation_ranks_are_checked_and_logged_before_any_setup(
        monkeypatch, tmp_path, caplog):
    """User decisions 2026-11-09: the v9 deck scores its 24 windows on 8 of
    the 32 training ranks, logged; a deck whose windows do not divide over the
    job and that names no scoring_ranks is refused right after the deck is
    read, before the model, optics or training data are built."""
    import logging

    import legoesm.ml.training as mlt

    def _reached(*a, **k):
        raise RuntimeError("reached setup past the preflight")

    monkeypatch.setattr(mlt, "TrainingConfig", _reached)
    deck = "config/wb/campaign/spectral_t63_ngcm_v9.yaml"
    monkeypatch.setattr(mod, "_mpi_rank_size", lambda: (0, 32))
    with caplog.at_level(logging.INFO, logger="wb_scale"):
        with pytest.raises(RuntimeError, match="reached setup"):
            mod._main(["--config", deck, "--mode", "neural_gcm"])
    assert "24 windows scored on 8 of 32 ranks (3 each)" in caplog.text

    bare = yaml.safe_load(open(deck))
    del bare["validation"]["scoring_ranks"]
    p = tmp_path / "bare.yaml"
    p.write_text(yaml.safe_dump(bare))
    with pytest.raises(ValueError, match=r"24 validation windows .* over 32 ranks"):
        mod._main(["--config", str(p), "--mode", "neural_gcm"])


def test_a_one_rank_gate_of_a_v9_deck_skips_validation(monkeypatch, caplog):
    """Voted 2026-11-09: the gate (required before every launch, usually one
    rank) never scores, so a deck scoring on 8 ranks must not stop it; the same
    deck without --gate-only on one rank is still refused."""
    import logging

    import legoesm.ml.training as mlt

    def _reached(*a, **k):
        raise RuntimeError("reached setup past the preflight")

    monkeypatch.setattr(mlt, "TrainingConfig", _reached)
    monkeypatch.setattr(mod, "_mpi_rank_size", lambda: (0, 1))
    deck = "config/wb/campaign/spectral_t63_ngcm_v9.yaml"
    with caplog.at_level(logging.INFO, logger="wb_scale"):
        with pytest.raises(RuntimeError, match="reached setup"):
            mod._main(["--config", deck, "--mode", "neural_gcm", "--gate-only"])
    assert "--gate-only: validation skipped (24 windows" in caplog.text
    with pytest.raises(ValueError, match="scoring_ranks 8 exceeds the job's 1 ranks"):
        mod._main(["--config", deck, "--mode", "neural_gcm"])


@pytest.mark.parametrize("deck", [
    "spectral_t63_ngcm_v9.yaml", "spectral_t63_ngcm_nolearnedembed_v9.yaml",
    "spectral_t63_ngcm_lr3e-3_e24.yaml"])
def test_the_24_window_decks_score_on_8_of_32_ranks(deck):
    """User 2026-11-09 (option 1): all three 24-window decks score on 8 ranks,
    3 windows each, on the windows they always validated on."""
    from legoesm.training import scale_build as sb

    yml = yaml.safe_load(open(f"config/wb/campaign/{deck}"))
    assert sb.validation_scoring_ranks(yml, 24, 32) == 8
    spec = {k: v for k, v in sb.wb_validation_spec(yml).items()
            if k != "scoring_ranks"}
    assert spec == sb._LEGACY_VALIDATION


def test_a_run_that_goes_on_from_another_flags_and_fingerprint(tmp_path):
    ckpt = tmp_path / "other.eqx"
    ckpt.write_bytes(b"parameters")
    common = ["--mode", "physics", "--epochs", "1", "--lr", "1e-3", "--optimizer", "adamw"]
    base = mod.build_scale_config_from_args(common)
    assert (base.init_from, base.first_sample) == (None, 0)
    cfg = mod.build_scale_config_from_args(
        common + ["--init-from", str(ckpt), "--first-sample", "1000"])
    assert (cfg.init_from, cfg.first_sample) == (str(ckpt), 1000)
    for bad in (["--first-sample", "-1"], ["--mode", "sfno_full", "--init-from", "x"]):
        with pytest.raises(SystemExit):
            mod.build_scale_config_from_args(bad)
    # A link of the chain that changes either refuses the saved state.
    yml = {"n_lat": 96, "n_lon": 192, "nlev": 32}
    fp = lambda c: mod._run_fingerprint(c, yml, 200, 12, 240, 1)  # noqa: E731
    assert not {"init_from_crc32", "first_sample"} & set(fp(base))
    first = fp(cfg)
    assert first["first_sample"] == 1000
    assert fp(cfg._replace(init_from=str(tmp_path / "other"))) == first   # .eqx implied
    ckpt.write_bytes(b"other parameters")
    assert fp(cfg)["init_from_crc32"] != first["init_from_crc32"]


def test_epoch_0_begins_at_the_first_sample_and_loses_none():
    import numpy as np

    from legoesm.training.data_parallel import epoch_permutation

    n, order = 50, mod._epoch_order_from(0, 50, 12)
    whole = epoch_permutation(0, 0, n)
    np.testing.assert_array_equal(order(0), np.r_[whole[12:], whole[:12]])
    np.testing.assert_array_equal(order(1), epoch_permutation(0, 1, n))
    np.testing.assert_array_equal(mod._epoch_order_from(0, n)(0), whole)
    assert mod._epoch_order_from(None, n) is None
    for seed, first in ((None, 1), (0, 50), ("0", 0), (True, 0)):
        with pytest.raises(SystemExit):
            mod._epoch_order_from(seed, n, first)


def test_init_from_starts_from_the_saved_parameters(tmp_path, monkeypatch):
    """The trainer's own path from the option to the first use of the parameters;
    a checkpoint trained with other dycore options is refused."""
    import legoesm.training.scale_build as sb
    from legoesm.ml.checkpoint_io import (
        DYCORE_OPTION_KEYS, CheckpointDycoreMismatch, write_dycore_record)
    from legoesm.ml.training import save_checkpoint
    from legoesm.training.aimip_params import AIMIPClassicalParams

    class Reached(Exception):
        pass

    def make_run_seg(params):
        raise Reached(float(params.raw_values["cloud_rh_crit"]))

    knob = ["cloud_rh_crit"]
    start = AIMIPClassicalParams.from_defaults(trainable=knob)
    other = AIMIPClassicalParams.from_defaults(
        trainable=knob, declared={"cloud_rh_crit": 0.7})
    raw = [float(p.raw_values["cloud_rh_crit"]) for p in (start, other)]
    assert raw[0] != raw[1]
    monkeypatch.setattr(sb, "build_mode_components", lambda *a, **k: (
        None, None, None, start, make_run_seg, None, 900.0))
    path = tmp_path / "step1000.eqx"
    save_checkpoint(other, path)
    run = ["--config", "config/wb/campaign/spectral_t63_cam6_tier3_v14_speedy.yaml",
           "--mode", "physics", "--training-core", "spectral"]
    with pytest.raises(Reached, match=str(raw[0])):
        mod._main(run)
    with pytest.raises(Reached, match=str(raw[1])):
        mod._main(run + ["--init-from", str(path)])
    write_dycore_record(path, dict.fromkeys(DYCORE_OPTION_KEYS, True))
    with pytest.raises(CheckpointDycoreMismatch, match="--init-from"):
        mod._main(run + ["--init-from", str(path)])


def test_the_trainer_hands_the_cut_per_part_to_its_optimizer(tmp_path):
    import ast

    calls = [n for n in ast.walk(ast.parse(Path(mod.__file__).read_text()))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "TrainingConfig"
             and n.keywords]
    assert len(calls) == 1
    assert {k.arg: getattr(k.value, "id", None) for k in calls[0].keywords}[
        "grad_clip_per_part"] == "_per_part"
    deck = yaml.safe_load(
        open("config/wb/campaign/spectral_t63_cam6_tier3_v14_speedy.yaml"))
    p = tmp_path / "typo.yaml"
    p.write_text(yaml.safe_dump({**deck, "grad_clip_per_part": "yes"}))
    with pytest.raises(SystemExit, match="grad_clip_per_part must be true or false"):
        mod._main(["--config", str(p), "--mode", "physics", "--training-core", "spectral"])
