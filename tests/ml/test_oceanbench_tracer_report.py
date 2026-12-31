"""Known answers and planted invalid receipts for the read-only tracer report."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.validate.ocean_fidelity import oceanbench_tracer_report as R


def receipt():
    diagnostics = {f: {region: {metric: [value, value * 3]
        for metric, value in dict(mae=1., rmse=2., bias=-1., weight=10.).items()}
        for region in R.REGIONS} for f in ('T', 'S')}
    rows = [dict(date=date, status='COMPLETE', energy_loss=score,
        deterministic_loss=score / 2, deterministic_daily=[score / 2] * 2,
        all_fields_finite=True, tracer_errors_daily=copy.deepcopy(diagnostics))
        for date, score in (('2018-01-05', 1.), (R.SEAM, 3.))]
    return dict(status='COMPLETE', tracer_coastal_definition='land_column_4neighbor_periodic_lon_v1', protocol=dict(dates=[r['date'] for r in rows],
        deterministic_days=2, source=dict(commit='fixture', dirty=0)),
        per_date=rows, energy_mean=2.)


def write(tmp_path, data):
    p = tmp_path / 'energy_eval.json'
    p.write_text(json.dumps(data))
    return p


def test_report_reuses_energy_and_reduces_daily_errors(tmp_path, capsys):
    p = write(tmp_path, receipt())
    out = R.summarize(p)
    assert out['summaries']['all_dates']['energy'] == 2.
    assert out['summaries']['without_2020-12-29']['energy'] == 1.
    assert out['summaries']['all_dates']['tracers']['T']['volume']['mae'] == dict(daily_mean=2., last_day=3.)
    R.main([str(p), '--json-out', str(tmp_path / 'report.json')])
    assert 'TRACER_REPORT_DONE' in capsys.readouterr().out
    assert json.loads((tmp_path / 'report.json').read_text())[0]['source']['commit'] == 'fixture'


def test_historical_and_partial_scores_do_not_invent_measurements(tmp_path):
    d = receipt()
    for r in d['per_date']:
        del r['tracer_errors_daily']
    assert R.summarize(write(tmp_path, d))['summaries']['all_dates']['tracers'] is None
    d['status'] = 'UNMEASURED'
    d['per_date'][1] = dict(date=R.SEAM, status='UNMEASURED')
    out = R.summarize(write(tmp_path, d))
    assert out['status'] == 'UNMEASURED' and out['summaries'] == {}
    d['status'] = 'COMPLETE'
    with pytest.raises(ValueError, match='missing dates'):
        R.summarize(write(tmp_path, d))


@pytest.mark.parametrize('bad', ['nan', 'weight', 'days', 'protocol', 'energy', 'finite'])
def test_planted_invalid_receipt_is_rejected(tmp_path, bad):
    d = receipt()
    r = d['per_date'][0]
    if bad == 'nan': r['tracer_errors_daily']['T']['volume']['mae'][0] = float('nan')
    if bad == 'weight': r['tracer_errors_daily']['T']['volume']['weight'][0] = -1.
    if bad == 'days': r['tracer_errors_daily']['T']['surface']['mae'].pop()
    if bad == 'protocol': d['protocol']['dates'].reverse()
    if bad == 'energy': d['energy_mean'] = 1.
    if bad == 'finite': r['all_fields_finite'] = False
    with pytest.raises(ValueError):
        R.summarize(write(tmp_path, d))


def test_empty_coasts_are_unmeasured_and_json_safe(tmp_path):
    d = receipt()
    for row in d['per_date']:
        for f in ('T', 'S'):
            raw = row['tracer_errors_daily'][f]['coastal_volume']
            raw['weight'] = [0., 0.]
            for k in R.METRICS: raw[k] = [float('nan')] * 2
    out = R.summarize(write(tmp_path, d))
    assert out['summaries']['all_dates']['tracers']['S']['coastal_volume']['rmse'] == dict(daily_mean=None, last_day=None)
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize('definition', [None, '', 42])
def test_measured_receipt_requires_named_coastal_definition(tmp_path, definition):
    d = receipt()
    d['tracer_coastal_definition'] = definition
    with pytest.raises(ValueError, match='coastal definition'):
        R.summarize(write(tmp_path, d))


def test_paired_differences_are_signed_and_printed(tmp_path, capsys):
    before = write(tmp_path, receipt())
    baseline = R.summarize(before)
    d = receipt()
    for i, row in enumerate(d['per_date']):
        for f in ('T', 'S'):
            for region in R.REGIONS:
                for metric in R.METRICS:
                    row['tracer_errors_daily'][f][region][metric] = [v + i + 1
                        for v in row['tracer_errors_daily'][f][region][metric]]
        row['energy_loss'] += i + 1
        row['deterministic_loss'] += i + 1
        row['deterministic_daily'] = [row['deterministic_loss']] * 2
    d['energy_mean'] = 3.5
    after = tmp_path / 'after.json'
    after.write_text(json.dumps(d))
    paired = R.paired_difference(baseline, R.summarize(after))
    assert [r['energy'] for r in paired['per_date']] == [1., 2.]
    assert [r['deterministic'] for r in paired['per_date']] == [1., 2.]
    for i, row in enumerate(paired['per_date']):
        for f in ('T', 'S'):
            for region in R.REGIONS:
                for metric in R.METRICS:
                    assert row['tracers'][f][region][metric] == dict(daily_mean=i+1., last_day=i+1.)
    R.main([str(before), str(after), '--metric', 'rmse', '--json-out', str(tmp_path / 'paired.json')])
    output = capsys.readouterr().out
    assert 'mean of per-date RMS, not period RMS' in output
    assert 'Paired differences: candidate minus' in output
    assert '2018-01-05 | 1 | 1 | 1 | 1' in output
    assert '2020-12-29 | 2 | 2 | 2 | 2' in output
    assert json.loads((tmp_path / 'paired.json').read_text())[1]['paired_difference'] == paired


@pytest.mark.parametrize('bad', ['definition', 'weight', 'dates', 'window', 'missing_tracers'])
def test_pairing_refuses_incompatible_receipts(tmp_path, bad):
    d = receipt()
    baseline = R.summarize(write(tmp_path, d))
    if bad == 'definition': d['tracer_coastal_definition'] = 'beside_closed_face_v0'
    if bad == 'weight': d['per_date'][1]['tracer_errors_daily']['S']['coastal_surface']['weight'][0] += 1.
    if bad == 'dates':
        d['per_date'].reverse()
        d['protocol']['dates'].reverse()
    if bad == 'window':
        d['protocol']['deterministic_days'] = 1
        for row in d['per_date']:
            row['deterministic_daily'].pop()
            for f in ('T', 'S'):
                for region in R.REGIONS:
                    for metric in (*R.METRICS, 'weight'):
                        row['tracer_errors_daily'][f][region][metric].pop()
    if bad == 'missing_tracers': del d['per_date'][1]['tracer_errors_daily']
    candidate = R.summarize(write(tmp_path, d))
    with pytest.raises(ValueError, match='paired'):
        R.paired_difference(baseline, candidate)


def test_paired_historical_empty_and_partial_receipts(tmp_path):
    d = receipt()
    for row in d['per_date']:
        for f in ('T', 'S'):
            raw = row['tracer_errors_daily'][f]['coastal_volume']
            raw['weight'] = [0., 0.]
            for k in R.METRICS: raw[k] = [float('nan')] * 2
    report = R.summarize(write(tmp_path, d))
    delta = R.paired_difference(report, report)
    assert delta['per_date'][0]['tracers']['T']['coastal_volume']['rmse']['last_day'] is None
    for row in d['per_date']: del row['tracer_errors_daily']
    del d['tracer_coastal_definition']
    report = R.summarize(write(tmp_path, d))
    assert R.paired_difference(report, report)['per_date'][0]['tracers'] is None
    d['status'] = 'UNMEASURED'
    d['per_date'][1] = dict(date=R.SEAM, status='UNMEASURED')
    partial = R.summarize(write(tmp_path, d))
    assert R.paired_difference(report, partial)['per_date'][1]['status'] == 'UNMEASURED'
