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
