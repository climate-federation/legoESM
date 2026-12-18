"""Direct checks for the CPU timing instruments, without compiling CAM6."""
import jax.numpy as jnp
import pytest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from scripts.bench.profile_wb_classical import measure, stage_spec, gradient_records, combine_gradient_scenes, ulp_evidence
from scripts.bench.bench_speedy_vs_spectral import build_case
from scripts.bench.count_wb_kernel_launches import component, count
from scripts.plot.plot_classical_profile_review import profile_rows, stacked_upper_limit


def test_production_curriculum_stage_selection():
    deck = dict(n_epochs=4, loss=dict(train_leads_hours=[6, 12, 24, 72],
                                     train_curriculum_hours=[6, 12, 24, 72]))
    assert stage_spec(deck, 1) == ((6, 12, 24, 72), 1)
    assert stage_spec(deck, 4) == ((6, 12, 24, 72), 4)
    for bad in (0, 5):
        with pytest.raises(ValueError, match="stage"):
            stage_spec(deck, bad)
    deck["n_epochs"] = 3
    with pytest.raises(ValueError, match="equal"):
        stage_spec(deck, 1)


def test_measure_executes_each_repeat_and_returns_last_tree():
    calls = []

    def call(x):
        calls.append(len(calls) + 1)
        return {"result": x * calls[-1]}

    elapsed, result = measure(call, (jnp.array(2.0),), 3)
    assert calls == [1, 2, 3]
    assert len(elapsed) == 3 and all(t >= 0 for t in elapsed)
    assert float(result["result"]) == 6.0


def test_dycore_case_has_common_levels_constants_and_nonrest_input():
    from legoesm import constants
    case = build_case(3, 4, 600.0)
    grid, sigma, state, carry = case[:4]
    spectral_cfg, speedy_cfg = case[-2:]
    assert sigma.n_levels == 4
    assert grid.n_max == 3
    assert float(jnp.abs(state.T_hat.data[3]).max()) > 0
    assert carry.prev is state and carry.curr is state
    assert spectral_cfg.g == speedy_cfg.grav == constants.g
    assert speedy_cfg.rgas == constants.R_d
    assert speedy_cfg.akap == constants.kappa
    assert not state.tracers
    assert spectral_cfg.si_substeps == 3
    assert spectral_cfg.dealiasing_fraction == 0.667


def test_thin_deck_only_changes_sampling_epoch_budget_and_validation_enable():
    root = Path(__file__).resolve().parents[2]
    decks = root / "config/wb/campaign"
    old = yaml.safe_load((decks / "spectral_t63_cam6_tier3_v9.yaml").read_text())
    thin = yaml.safe_load((decks / "spectral_t63_cam6_tier3_v10_thin_proposal.yaml").read_text())
    # v9 inherits this pin from make_aimip_classical_spectral_physics;
    # the proposal names that same law to satisfy deck hygiene.
    pin = "atm.micro.MorrisonConfig"
    assert thin["classical"]["param_fixed"][pin]["warm_rain_scheme"] == "kk2000"
    old["classical"]["param_fixed"][pin]["warm_rain_scheme"] = "kk2000"
    diff = {k for k in old.keys() | thin.keys() if old.get(k) != thin.get(k)}
    assert diff == {"train_windows", "n_val_windows"}
    assert thin["n_epochs"] == 4 and thin["n_val_windows"] == 24
    windows = thin["train_windows"]
    assert len(windows) == 60 and len({tuple(w) for w in windows}) == 60
    for year in range(2015, 2020):
        expected = [(year, int((np.datetime64(f"{year}-{m:02}-{1 + ((year - 2015) * 12 + m - 1) * 11 % 28:02}") -
                               np.datetime64(f"{year}-01-01")) /
                              np.timedelta64(1, "D")), 1)
                    for m in range(1, 13)]
        assert [tuple(w) for w in windows if w[0] == year] == expected
    # Actual production indexing, no ERA5 download or duplicated calendar logic.
    from legoesm.training import scale_build as sb
    cfg = SimpleNamespace(training_core="spectral", smoke=False)
    times = np.arange(np.datetime64("2015-01-01T00"),
                      np.datetime64("2021-01-01T00"), np.timedelta64(6, "h"))
    _, stride, _ = sb.wb_lead_strides(cfg, thin, 6)
    idx = list(sb._training_sample_indices(cfg, thin, times, 4, stride))
    old_idx = list(sb._training_sample_indices(cfg, old, times, 4, stride))
    assert len(idx) == 240
    assert len(old_idx) == 7292  # Last 12 ICs target the held-out 2020 year.
    assert all(str(times[tg])[:4] != "2020" for _, _, tg in idx)
    assert stage_spec(thin, 4)[1] == 4


def test_gradient_records_flat_paths_and_planted_zeros():
    params = {"a": jnp.ones(2), "nested": {"b": jnp.ones(1)}}
    grads = {"a": jnp.zeros(2), "nested": {"b": jnp.array([3.])}}
    rows = gradient_records(params, grads)
    assert [(r["index"], r["path"], r["nonzero"]) for r in rows] == [
        (0, "['a']", False), (1, "['nested']['b']", True)]
    assert rows[1]["max_abs"] == 3.
    # A missing leaf must fail instead of assigning the next path to it.
    with pytest.raises(ValueError, match="paths"):
        gradient_records(params, {"a": grads["a"]})
    rows = gradient_records(params, {"a": jnp.array([float('nan'), 0.]),
                                     "nested": grads["nested"]})
    assert not rows[0]["finite"]


def test_cuda_trace_duration_join_overlap_and_missing_source(tmp_path):
    import sqlite3
    from scripts.bench.analyze_wb_cuda_trace import analyze
    dbpath = tmp_path / "trace.sqlite"
    with sqlite3.connect(dbpath) as db:
        db.executescript('''
        CREATE TABLE StringIds(id INTEGER, value TEXT);
        INSERT INTO StringIds VALUES(1, 'fusion_1'), (2, 'cufft_radix'),
          (3, 'mystery'), (4, 'cuLaunchKernel');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER,
          demangledName INTEGER, shortName INTEGER, deviceId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,100,1,1,0),
          (50,200,2,2,0), (300,350,3,3,0);
        CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER(nameId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES(4), (4), (4);
        ''')
    symbols = {"fusion_1": {("atmosphere/physics/turbulence/clubb.py:mix", "fwd")}}
    r = analyze(dbpath, symbols)
    assert r["kernel_executions"] == 3
    assert r["kernel_sum_s"] == pytest.approx(300e-9)
    assert r["kernel_union_s"] == pytest.approx(250e-9)
    assert r["kernel_span_s"] == pytest.approx(350e-9)
    assert r["component_kernel_s"]["CLUBB"] == pytest.approx(100e-9)
    assert r["library_name_share"]["FFT (name-identified)"] == .5
    assert sum(r["api_launch_counts"].values()) == 3
    missing = analyze(dbpath)
    assert "CLUBB" not in missing["component_kernel_s"]
    # A partial symbol name must not manufacture ownership.
    wrong = analyze(dbpath, {"fusion": symbols["fusion_1"]})
    assert "CLUBB" not in wrong["component_kernel_s"]
    with sqlite3.connect(dbpath) as db:
        db.execute('DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL')
    with pytest.raises(ValueError, match="nonempty"):
        analyze(dbpath, symbols)


def test_native_trace_reconciliation_rejects_planted_count_and_time_errors(tmp_path):
    from scripts.bench.analyze_wb_cuda_trace import reconcile_native
    native = tmp_path / "native.csv"
    native.write_text("Processing...\nTime (%),Total Time (ns),Instances,Name\n100,300,3,k\n")
    assert reconcile_native(dict(kernel_executions=3, kernel_sum_s=300e-9), native)["passed"]
    for count, seconds in ((4, 300e-9), (3, 301e-9)):
        with pytest.raises(ValueError, match="reconciliation"):
            reconcile_native(dict(kernel_executions=count, kernel_sum_s=seconds), native)


def test_generated_loop_kernel_requires_unique_explicit_caller_source(tmp_path):
    from scripts.bench.analyze_wb_cuda_trace import hlo_symbols
    hlo = tmp_path / "loop.hlo"
    prefix = '''FileNames
1 "/runtime/legoesm/grids/gaussian.py"
FunctionNames
1 "scatter_coefficients"
FileLocations
1 file_name_id=1 function_name_id=1
StackFrames
1 file_location_id=1

%body (x: s32[]) -> s32[] {
  ROOT %fusion.1 = s32[] fusion(%x), kind=kLoop
}
%caller (x: s32[]) -> s32[] {
  %while.1 = s32[] while(%x), body=%body, metadata={op_name="scatter" stack_frame_id=1}
'''
    hlo.write_text(prefix + '}\n')
    assert hlo_symbols(hlo)["fusion_1"] == {("grids/gaussian.py:scatter_coefficients [enclosing while metadata]", "fwd")}
    # A second caller without a source must invalidate attribution.
    hlo.write_text(prefix + '  %while.2 = s32[] while(%x), body=%body\n}\n')
    assert hlo_symbols(hlo)["fusion_1"] == {("?", "unknown")}
    # Losing the sole explicit source must also remove the mapping.
    hlo.write_text(prefix.replace(' stack_frame_id=1', '') + '}\n')
    assert hlo_symbols(hlo)["fusion_1"] == {("?", "unknown")}


def test_stacked_limit_includes_a_planted_dominant_sedimentation_bar():
    assert stacked_upper_limit([5, 2000000, 3]) > 2000000
    assert stacked_upper_limit([0, 0]) == 1
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.plot.plot_classical_profile_review import validate_horizontal_bar_bounds
    fig, ax = plt.subplots()
    ax.barh(["other", "sedimentation"], [5, 2000000])
    ax.set_xlim(0, 1000000)  # Planted clipping must be detected on actual artists.
    with pytest.raises(ValueError, match="clipped"):
        validate_horizontal_bar_bounds(ax)
    ax.set_xlim(0, stacked_upper_limit([5, 2000000]))
    validate_horizontal_bar_bounds(ax)
    plt.close(fig)


def test_ulp_control_exposes_planted_baseline_drift_and_nonfinite_values():
    evidence = ulp_evidence(14., 14.125, 14.)
    assert evidence["ulp_loss_delta"] == .125 and evidence["ulp_repeatability_pass"]
    assert not ulp_evidence(14., 14.125, 14.25)["ulp_repeatability_pass"]
    with pytest.raises(ValueError, match="nonfinite"):
        ulp_evidence(14., float("nan"), 14.)


def test_scene_intersection_reconciles_retries_and_rejects_planted_mismatches():
    import copy
    metadata = dict(model_sha="m", deck_sha256="d", grid=[2, 4, 3], dt=1,
                    segment_steps=12, forecast_steps=12, adjoint_per_segment=6,
                    scored_leads=[6], precision_policy={}, trainable_leaf_shapes=[],
                    trainable_arrays=2, trainable_scalars=2, jax="j", jaxlib="l",
                    backend="gpu", devices=["cuda:0", "cuda:1"], hardware=["A100", "A100"],
                    resolved_classical={}, flags={"XLA_CLIENT_MEM_FRACTION": "0.9"},
                    effective_xla_flags="--xla_dump_to=/a --other=true")
    def scene(day, both=False):
        rows = [dict(index=i, path=f"p{i}", shape=[], dtype="float32",
                     finite=True, nonzero=(i == 1 and not both)) for i in range(2)]
        return dict(scene=[2015, day, "00UTC"], gradient_leaves=rows)
    first = dict(metadata, scenes=[scene(0)])
    rest = dict(metadata, scenes=[scene(90), scene(181, True)],
                effective_xla_flags="--other=true --xla_dump_to=/b")
    result = combine_gradient_scenes([first, rest])
    assert result["zero_intersection"] == [dict(index=0, path="p0")]
    assert result["zero_by_scene"]["181"] == [0, 1]
    with pytest.raises(ValueError, match="missing"):
        combine_gradient_scenes([first])
    with pytest.raises(ValueError, match="duplicate"):
        combine_gradient_scenes([first, first, rest])
    broken = copy.deepcopy(rest)
    broken["scenes"][0]["gradient_leaves"][0]["path"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        combine_gradient_scenes([first, broken])
    broken = copy.deepcopy(rest)
    broken["flags"]["XLA_CLIENT_MEM_FRACTION"] = "0.75"
    with pytest.raises(ValueError, match="allocator"):
        combine_gradient_scenes([first, broken])
    broken = copy.deepcopy(rest)
    broken["devices"] = ["cuda:0"]
    with pytest.raises(ValueError, match="different"):
        combine_gradient_scenes([first, broken])


@pytest.fixture
def kernel_dump(tmp_path):
    hlo = tmp_path / "hlo.txt"
    seq = tmp_path / "seq.txt"
    meta = tmp_path / "meta.txt"
    hlo.write_text('''FileNames
1 "/snapshot/packages/atmosphere/legoesm/atmosphere/physics/turbulence/clubb.py"
FunctionNames
1 "mixing_length"
FileLocations
1 file_name_id=1 function_name_id=1
StackFrames
1 file_location_id=1 parent_frame_id=0

%loop = () while(), backend_config={"known_trip_count":{"n":"3"}}
%condition = f64[] fusion(), metadata={op_name="jit(loss)" stack_frame_id=1}
%body = f64[] fusion(), metadata={op_name="transpose(jit(loss))" stack_frame_id=1}
''')
    seq.write_text('''001: kWhile
condition:
    002: kKernel profile_annotation=condition
  body:
    003: kKernel profile_annotation=body
004: kKernel profile_annotation=absent
005: kFft
''')
    meta.write_text('profile_annotation: "loop"\nthunk_id: 1\n')
    return hlo, seq, meta


def test_kernel_counter_loop_condition_and_unknown_attribution(kernel_dump):
    report = count(*kernel_dump)
    assert report["kernel_upper_bound"] == 8  # <=4 condition, 3 body, 1 unknown.
    rows = {(r["component"], r["direction"]): r["kernels"] for r in report["rows"]}
    assert rows == {("CLUBB", "fwd"): 4, ("CLUBB", "bwd"): 3,
                    ("unattributed", "unknown"): 1}
    assert report["excluded_thunks"] == {"kFft": 1}


def test_kernel_counter_planted_unknown_trip_refuses(kernel_dump):
    hlo, seq, meta = kernel_dump
    hlo.write_text(hlo.read_text().replace('"known_trip_count":{"n":"3"}', ""))
    with pytest.raises(ValueError, match="unknown loop trip"):
        count(hlo, seq, meta)


def test_kernel_counter_planted_source_omission_is_visible(kernel_dump):
    hlo, seq, meta = kernel_dump
    hlo.write_text(hlo.read_text().replace("stack_frame_id=1", "stack_frame_id=99"))
    report = count(hlo, seq, meta)
    assert sum(r["kernels"] for r in report["rows"]
               if r["component"] == "unattributed") == 8


def test_kernel_counter_explicit_loop_owner_and_planted_omission(kernel_dump):
    hlo, seq, meta = kernel_dump
    text = hlo.read_text().replace(
        '%loop = () while(),',
        '%loop = () while(), metadata={stack_frame_id=1},')
    # Compiler-generated child kernels have no source. Only an explicit
    # enclosing loop may supply the selected attribution.
    text = text.replace('stack_frame_id=1}', 'stack_frame_id=99}')
    text = text.replace('%loop = () while(), metadata={stack_frame_id=99}',
                        '%loop = () while(), metadata={stack_frame_id=1}')
    hlo.write_text(text)
    owner = 'atmosphere/physics/turbulence/clubb.py:mixing_length'
    r = count(hlo, seq, meta, enclosing_loop_source=owner)
    assert r['kernel_upper_bound'] == 8
    assert sum(x['kernels'] for x in r['sources'] if x['source'] == owner) == 7
    hlo.write_text(text.replace('metadata={stack_frame_id=1}', ''))
    r = count(hlo, seq, meta, enclosing_loop_source=owner)
    assert not any(x['source'] == owner for x in r['sources'])


def test_speedy_matched_vg_identity_and_planted_failures():
    import copy
    from scripts.plot.plot_wb_speedy_trial import validate_vg_pair, validate_vg_protocol
    keys = ('model_sha', 'deck_sha256', 'probe_sha256', 'parameters_and_sample_sha256',
            'grid', 'dt', 'segment_steps', 'adjoint_per_segment', 'scored_leads',
            'forecast_steps', 'precision_policy', 'hardware', 'devices',
            'trainable_leaf_shapes', 'resolved_classical', 'scene', 'sigma_arrays')
    a = dict.fromkeys(keys, 'identical-fixture')
    a.update(flags={'XLA_CLIENT_MEM_FRACTION': '0.9'}, effective_xla_flags='--xla_dump_to=/a',
             status='complete', argv={'mode': 'vg', 'fp64': True},
             resolved_dycore='spectral_pe', warm_s=[4., 5., 6., 7., 8.],
             gradient_leaves=[{'finite': True}], trainable_arrays=1, loss=1.,
             compile_s=10., executable_memory_bytes={'temp_size_in_bytes': 100})
    b = copy.deepcopy(a)
    b.update(resolved_dycore='speedy', warm_s=[2., 2.5, 3., 3.5, 4.],
             effective_xla_flags='--xla_dump_to=/b')
    assert validate_vg_pair(a, b)['whole_step_speedup'] == 2.
    assert validate_vg_protocol(a | {'status': 'compiled'}, b | {'status': 'compiled'})
    # Compiled metadata can establish protocol identity despite rejected
    # gradients, but it cannot compare an arm/file against itself.
    with pytest.raises(ValueError, match='distinct'):
        validate_vg_protocol(a, copy.deepcopy(a))
    with pytest.raises(ValueError, match='VG'):
        validate_vg_protocol(a, b | {'argv': {'mode': 'fwd', 'fp64': True}})
    for key, bad in [('parameters_and_sample_sha256', 'wrong'),
                     ('hardware', 'different'), ('resolved_dycore', 'spectral_pe'),
                     ('warm_s', [2.]), ('gradient_leaves', [{'finite': False}]),
                     ('loss', float('nan')), ('status', 'compiled_only')]:
        planted = copy.deepcopy(b)
        planted[key] = bad
        with pytest.raises(ValueError):
            validate_vg_pair(a, planted)


def test_cam6_control_compare_protocol_and_detach():
    from scripts.validate.wb_speedy_coupled_controls import compare_controls
    keys = ('probe_sha256', 'input_sha256', 'model_sha', 'speedy_source_sha256', 'grid', 'dt', 'jax', 'precision',
            'backend', 'eps', 'h')
    ad = dict.fromkeys(keys, 'identical-fixture') | {'ad': 2.}
    fd = dict.fromkeys(keys, 'identical-fixture') | {'finite_difference': 2.000001}
    assert compare_controls(ad, fd)['ad_fd_status'] == 'PASS'
    with pytest.raises(ValueError, match='mismatch'):
        compare_controls(ad, fd | {'input_sha256': 'wrong'})
    with pytest.raises(ValueError, match='mismatch'):
        compare_controls(ad, fd | {'model_sha': 'wrong-source'})
    with pytest.raises(ValueError, match='nonzero'):
        compare_controls(ad | {'ad': 0.}, fd)
    with pytest.raises(AssertionError):
        compare_controls(ad, fd | {'finite_difference': 3.})


def test_kernel_counter_zero_trip_condition_upper_bound(kernel_dump):
    hlo, seq, meta = kernel_dump
    hlo.write_text(hlo.read_text().replace('"n":"3"', '"n":"0"'))
    report = count(hlo, seq, meta)
    assert report["kernel_upper_bound"] == 2  # At most one condition plus outside kernel.


def test_plot_missing_measurement_is_not_zero_and_cpu_is_not_gpu():
    rows = profile_rows()
    assert rows[0] == ("VG, 12 model steps (s)", 541, 193, None)
    assert all(row[-1] is None for row in rows)
    with pytest.raises(ValueError, match="both FWD and VG"):
        profile_rows({"backend": "gpu"}, None)
    with pytest.raises(ValueError, match="real 16-GPU"):
        profile_rows({"backend": "cpu", "devices": ["cpu"]}, {})


def test_profile_comparison_rejects_runtime_policy_mismatch():
    base = dict(backend="gpu", devices=list(range(16)), model_sha="model",
                deck_sha256="deck", grid=[96, 192, 32], dt=1800,
                precision_policy={"compute": "fp32"}, segment_steps=12,
                adjoint_per_segment=6, scored_leads=[6], jax="0.10.0",
                jaxlib="0.10.0", compile_protocol="cold",
                persistent_jit_cache_enabled=False, warm_median_s=193,
                effective_xla_flags="--xla_gpu_experimental_enable_fusion_autotuner=false --xla_dump_to=/fwd")
    for key in ("build_s", "table_warmup_s", "sample_list_s", "first_sample_read_s",
                "cached_sample_read_s", "placement_s", "shape_trace_s", "lower_s",
                "compile_s", "first_s"):
        base[key] = 1.0
    vg = dict(base, effective_xla_flags=base["effective_xla_flags"].replace("/fwd", "/vg"))
    assert profile_rows(base, vg)[0][-1] == 193
    for key, value in (("jaxlib", "0.9.2"), ("persistent_jit_cache_enabled", True),
                       ("effective_xla_flags", vg["effective_xla_flags"].replace("=false", "=true"))):
        with pytest.raises(ValueError, match="different profile inputs"):
            profile_rows(base, dict(vg, **{key: value}))
    from scripts.plot.plot_classical_profile_followup import convection_ablation_evidence
    on = dict(base, devices=["cuda:0"], hardware=["A100"], scene=[2015, 0, "00UTC"],
              resolved_classical={"convection": "zhang_mcfarlane", "cloud": "cam6_clubb"},
              trainable_arrays=115)
    off = dict(on, resolved_classical={"convection": "none", "cloud": "cam6_clubb"}, trainable_arrays=105)
    a = dict(kernel_upper_bound=1000, rows=[dict(component="ZM", kernels=10)])
    b = dict(kernel_upper_bound=900, rows=[])
    result = convection_ablation_evidence(a, b, on, off)
    assert result["total_delta_off_minus_on"] == -100
    assert result["zm_delta_off_minus_on"] == -10
    assert result["attribution_visibility_supported"]
    with pytest.raises(ValueError, match="scene"):
        convection_ablation_evidence(a, b, on, dict(off, scene=[2015, 90, "00UTC"]))
    with pytest.raises(ValueError, match="selector"):
        convection_ablation_evidence(a, b, on, dict(off, resolved_classical={"convection": "none", "cloud": "none"}))
    assert not convection_ablation_evidence(a, dict(b, rows=a["rows"]), on, off)["attribution_visibility_supported"]
    from scripts.plot.plot_classical_profile_followup import validate_trace_pair
    profile = dict(on, trainable_leaf_shapes=["x"], parameters_and_sample_sha256="digest",
                   fingerprint_scene=on["scene"], sample_leaf_dtypes=["float32"], argv=dict(mode="fwd"))
    trace = dict(profile=profile, native_reconciliation=dict(passed=True))
    vg_trace = dict(trace, profile=dict(profile, argv=dict(mode="vg")))
    validate_trace_pair(trace, vg_trace)
    with pytest.raises(ValueError, match="distinct FWD and VG"):
        validate_trace_pair(trace, trace)
    for key, value in (("parameters_and_sample_sha256", "wrong"), ("trainable_leaf_shapes", ["y"]),
                       ("scene", [2015, 90, "00UTC"]), ("grid", [96, 192, 16])):
        with pytest.raises(ValueError, match="different"):
            validate_trace_pair(trace, dict(vg_trace, profile=dict(vg_trace["profile"], **{key: value})))
    with pytest.raises(ValueError, match="native reconciliation"):
        validate_trace_pair(trace, dict(vg_trace, native_reconciliation=dict(passed=False)))


def test_kernel_counter_conditional_uses_largest_branch(kernel_dump):
    hlo, seq, meta = kernel_dump
    seq.write_text(seq.read_text() + '''006: kConditional
  false_branch:
    007: kKernel profile_annotation=body
    008: kKernel profile_annotation=body
  true_branch:
    009: kKernel profile_annotation=condition
''')
    result = count(hlo, seq, meta)
    assert result["conditional_upper_bound"]
    assert result["kernel_upper_bound"] == 10


def test_shared_solver_source_does_not_claim_dycore_ownership():
    assert component("timestepping/tridiagonal.py:solve_tridiagonal") == "shared tridiagonal"
    assert component("timestepping/time_filters.py:raw_filter") == "shared timestepping"
    assert component("atmosphere/dynamics/gcm/spectral_pe.py:spectral_pe_tendencies") == "dycore/transforms"
    assert component("atmosphere/physics/turbulence/clubb.py:mixing_length") == "CLUBB"
    assert component("atmosphere/dynamics/gcm/spectral_pe.py:T_pressure_surface_correction_hat") == "dycore/transforms"
    assert component("training/near_surface_head.py:apply_head") == "loss/other"
    assert component("training/losses.py:surface_field_terms") == "loss/other"
    assert component("atmosphere/physics/surface/surface_fluxes.py:compute_fluxes") == "surface"
    assert component("core/bulk_flux.py:compute_bulk_fluxes") == "surface"
    assert component("atmosphere/physics/convection/_zm_dilute.py:invert_entropy") == "ZM"
    assert component("atmosphere/physics/convection/_zm_cam6.py:closure") == "ZM"
    assert component("training/_zm_unrelated.py:other") == "loss/other"
