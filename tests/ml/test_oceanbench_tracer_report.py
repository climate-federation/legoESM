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
    return dict(status='COMPLETE', protocol=dict(dates=[r['date'] for r in rows],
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
