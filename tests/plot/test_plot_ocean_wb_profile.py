"""Planted idle gap and overlap verify the GPU trace accounting."""
import importlib.util
from pathlib import Path
import pytest

SPEC = importlib.util.spec_from_file_location('plot_profile', Path(__file__).resolve().parents[2] / 'scripts/plot/plot_ocean_wb_profile.py')
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_union_overlapping_streams_and_gap():
    assert M.interval_union([(0,3),(2,5),(7,8)]) == 6
    assert M.interval_union([]) == 0


def test_trace_reports_idle_and_launches():
    events = [{'ph':'M','name':'process_name','pid':1,'args':{'name':'/device:GPU:0'}},
              {'ph':'M','name':'thread_name','pid':1,'tid':2,'args':{'name':'stream #1'}},
              {'ph':'X','name':'profile_warm_forward','ts':0,'dur':10,'pid':3,'tid':4},
              {'ph':'X','name':'fusion','ts':0,'dur':3,'pid':1,'tid':2},
              {'ph':'X','name':'fusion','ts':7,'dur':3,'pid':1,'tid':2}]
    result = M.summarize_trace(events)['profile_warm_forward']
    assert result['gpu_events'] == 2
    assert result['idle_fraction'] == pytest.approx(.4)
    # Removing a real kernel must increase measured idle.
    changed = M.summarize_trace(events[:-1])['profile_warm_forward']
    assert changed['idle_fraction'] == pytest.approx(.7)


def test_missing_gpu_trace_is_unknown_not_idle():
    result = M.summarize_trace([{'ph':'X','name':'profile_warm_forward','ts':0,'dur':10}])
    assert result['profile_warm_forward']['idle_fraction'] is None


def test_capacity_record_does_not_require_scalar_forward(tmp_path):
    import json
    source = tmp_path / 'capacity.json'
    source.write_text(json.dumps({'batch_size':2, 'days':1,
        'value_and_grad_warm_s':[4.,4.1], 'value_and_grad_executable_memory':{'temp_size_in_bytes':123}}))
    M.main([str(source), '--out', str(tmp_path/'figures')])
    result = json.loads((tmp_path/'figures/batch_summary.json').read_text())
    assert result['batch_size'] == 2
    assert result['warm_s'] == [4.,4.1]


def test_raw_xplane_retains_gpu_events_and_aligned_windows(tmp_path):
    space = M.xspace_class()()
    host = space.planes.add(name='/host:CPU')
    md = host.event_metadata.add(key=1)
    md.value.name = 'profile_warm_forward'
    line = host.lines.add(id=1, name='host', timestamp_ns=1000000000)
    line.events.add(metadata_id=1, offset_ps=0, duration_ps=10000000)
    gpu = space.planes.add(name='/device:GPU:0')
    md = gpu.event_metadata.add(key=2)
    md.value.name = 'fusion'
    line = gpu.lines.add(id=2, name='Stream #1', timestamp_ns=1000000001)
    line.events.add(metadata_id=2, offset_ps=0, duration_ps=3000000)
    line.events.add(metadata_id=2, offset_ps=7000000, duration_ps=2000000)
    path = tmp_path/'xplane.pb'
    path.write_bytes(space.SerializeToString())
    result = M.summarize_xplane(path, 1)['windows']['profile_warm_forward']
    assert result['kernel_count'] == 2
    assert result['idle_fraction'] == pytest.approx(.5)
    assert result['window_s'] == pytest.approx(1e-5)


def test_truncated_export_cannot_publish_false_idle():
    chrome = {'profile_warm_forward':{'gpu_events':2,'idle_fraction':.8}}
    result = M.reconcile_trace_exports(chrome, {'profile_warm_forward':{'gpu_events':10}})
    assert result['profile_warm_forward']['idle_fraction'] is None
    assert result['profile_warm_forward']['incomplete_export']
    assert result['profile_warm_forward']['gpu_events_lower_bound'] == 2
    complete = {'profile_warm_forward':{'gpu_events':10,'idle_fraction':.2}}
    assert M.reconcile_trace_exports(complete, {'profile_warm_forward':{'gpu_events':10}}) == complete


def test_two_day_extrapolation_is_normalized_per_day(tmp_path):
    import json
    source = tmp_path/'profile.json'
    source.write_text(json.dumps({'days':2,'date':'fixture','names':['x'],'setup_s':{},
        'forward_compile_s':10., 'value_and_grad_compile_s':20., 'epoch_mae_compile_s':30.,
        'loss':40., 'gradients':[2.],
        'forward_warm_s':[4.,4.], 'value_and_grad_warm_s':[50.,50.], 'epoch_mae_warm_s':[4.,4.]}))
    import gzip
    (tmp_path/'trace').mkdir()
    with gzip.open(tmp_path/'trace/capped.trace.json.gz','wt') as f:
        events = [{'ph':'M','name':'process_name','pid':1,'args':{'name':'GPU:0'}},
                  {'ph':'M','name':'thread_name','pid':1,'tid':2,'args':{'name':'Stream #1'}},
                  {'ph':'X','name':'profile_warm_forward','ts':0,'dur':10},
                  {'ph':'X','name':'fusion','pid':1,'tid':2,'ts':1,'dur':2}]
        assert M.summarize_trace(events)['profile_warm_forward']['idle_fraction'] == pytest.approx(.8)
        json.dump({'traceEvents':events},f)
    reduced = tmp_path/'reduced.json'
    reduced.write_text(json.dumps({'days':2,'date':'fixture','names':['x'],'loss':39.,
        'gradients':[8.], 'value_and_grad_output_dtypes':['float32','float32'],
        'value_and_grad_hlo_f64_array_mentions':1,'value_and_grad_warm_s':[10.,10.]}))
    batch = tmp_path/'batch.json'
    batch.write_text(json.dumps({'days':2,'date':'fixture','names':['x'],'batch_size':2,
                                 'value_and_grad_warm_s':[60.,60.]}))
    M.main([str(source),'--fp32',str(reduced),'--batch',str(batch),'--out',str(tmp_path/'plots')])
    withheld = json.loads((tmp_path/'plots/batch_savings_withheld.json').read_text())
    assert withheld['eligible_training_saving'] is False
    assert withheld['measured_days'] == 2
    trace = json.loads((tmp_path/'plots/trace_summary.json').read_text())
    assert trace['windows']['profile_warm_forward']['idle_fraction'] is None
    result = json.loads((tmp_path/'plots/estimates.json').read_text())
    assert set(result['levers']) == {'Persistent compile reuse (5-epoch amortized ceiling)',
                                     'Omit epoch MAE (changes diagnostics; ceiling)'}
    comparison = json.loads((tmp_path/'plots/precision_comparison.json').read_text())
    assert comparison['eligible_training_saving'] is False
    assert result['six_day_16_sample_training_gpu_h'] == pytest.approx(2/3)
    assert result['levers']['Omit epoch MAE (changes diagnostics; ceiling)'] == pytest.approx(192/3600)


def test_ambiguous_xplanes_are_rejected(tmp_path):
    import json
    source = tmp_path/'profile.json'
    source.write_text(json.dumps({'days':1}))
    trace = tmp_path/'trace'
    trace.mkdir()
    (trace/'a.xplane.pb').touch(); (trace/'b.xplane.pb').touch()
    with pytest.raises(ValueError, match='Ambiguous XPlane'):
        M.main([str(source),'--out',str(tmp_path/'plots')])


def test_real6_budget_keeps_job_cost_and_signed_residual(tmp_path):
    import os
    base = 1797206400  # arbitrary fixture timestamp
    # Job 10000 s = 100 setup + 1000 gate + 5*1600 epochs + 800 D20 +100 shutdown.
    for name,offset in [('run_meta.json',1100),('training_history.jsonl',9100),
                        ('checkpoint.pkl',9100),('d20_diagnostic.npz',9900)]:
        path = tmp_path/name
        path.write_text('{}\n'*5 if 'history' in name else '{}')
        os.utime(path,(base+offset,base+offset))
    from datetime import datetime
    from zoneinfo import ZoneInfo
    stamp = lambda t: datetime.fromtimestamp(t,ZoneInfo('Europe/Brussels')).isoformat()[:19]
    log = tmp_path/'log'
    log.write_text(f'Start time : {stamp(base)}\nEnd time : {stamp(base+10000)}\nGATE PASSED (1000 s)')
    record = dict(gradient_warm_s=[50,50],mae_five_call_s=[55,55],mae_warm_s=[11,11],
                  gradient_compile_s=200,mae_compile_s=100)
    result = M.real6_budget(record,None,tmp_path,log)
    assert sum(result['job_components_s'].values()) == 10000
    assert result['observed_epoch_s'] == 1600
    assert result['duplicated_mae_majority_gap_verdict'] == 'CONFIRM'
    assert result['duplicated_mae_s_per_epoch'] == 704
    assert result['unattributed_s_per_epoch'] == -100  # preserve over-prediction
    assert result['levers']['MAE reuse four duplicate rollouts (estimate)'] == pytest.approx(704/3600)
    assert not any('Batch' in k for k in result['levers'])
    failed = M.real6_budget(record,{'status':'OOM','failure_log':'fixture.log'},tmp_path,log)
    assert failed['batch_status'] == 'OOM'
    assert failed['batch_failure_log'] == 'fixture.log'
    assert not any('Batch' in k for k in failed['levers'])
    # A planted missing MAE call changes the budget by 16*11, so this is not self-comparison.
    record['mae_five_call_s'] = [44,44]
    assert M.real6_budget(record,None,tmp_path,log)['unattributed_s_per_epoch'] == 76
    record['mae_five_call_s'] = [33,33]
    assert M.real6_budget(record,None,tmp_path,log)['duplicated_mae_majority_gap_verdict'] == 'REFUTE'


def test_mae_pair_plot_arithmetic_and_refusal(tmp_path):
    record = dict(verdict='CONFIRM', sample_count=2, estimated_epoch_s={'old':800.,'new':160.}, compile_s=90.)
    M.plot_mae_pair(record, tmp_path)
    import json
    data = json.loads((tmp_path/'mae_estimates.json').read_text())
    assert data['estimated_gpu_h_saved_per_epoch'] == 640/3600
    assert (tmp_path/'mae_before_after.png').read_bytes().startswith(b'\x89PNG')
    with pytest.raises(ValueError):
        M.plot_mae_pair(dict(record, verdict='REFUTE'), tmp_path)
