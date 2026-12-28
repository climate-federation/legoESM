"""Cheap forecast instrument controls; no dynamics or remote data."""
import copy
import json
import pickle
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.bench.wb_speedy_forecasts import (
    FIELDS, LEADS, diagnose_snapshot, load_cases, merge, sha, tree_sha, validate_pair)


def _arms():
    dates = ['2020-01-01', '2020-02-15', '2020-04-01', '2020-05-16',
             '2020-07-01', '2020-08-15', '2020-09-30', '2020-11-14']
    protocol = dict(n=8, dates=dates, leads=list(LEADS), fields=list(FIELDS))
    pe = dict(status='complete', model_sha='model', probe_sha256='probe', deck_sha256='deck',
        protocol=protocol, parameter_sha256='parameters', trainable_arrays=115,
        devices=['cuda:0', 'cuda:1'], hardware=['A100-80']*2, backend_policy_sha256='backend',
        pool='.9', preallocate='false', effective_xla_flags='same', dycore='spectral_pe',
        records=[dict(case=i, lead=lead, date=dates[i], status='FINITE') for i in range(8) for lead in LEADS])
    sp = copy.deepcopy(pe) | dict(dycore='speedy')
    return pe, sp


def test_shared_diagnostic_four_return_api_and_planted_bad_api():
    fields = {k: np.ones((3, 4)) for k in FIELDS}
    valid = {k: np.ones((3, 4), bool) for k in FIELDS}
    four = lambda *a, **kw: (fields, valid, np.arange(3), np.arange(4))
    pred, mask = diagnose_snapshot(None, None, None, four)
    assert np.array_equal(pred['ps'], fields['ps']) and mask['ps'].all()
    with pytest.raises(ValueError):
        diagnose_snapshot(None, None, None, lambda *a, **kw: (fields, valid))


def test_forecast_pair_identity_seasons_missing_duplicate_and_source_controls():
    pe, sp = _arms()
    assert validate_pair(pe, sp)
    for key in ('model_sha', 'probe_sha256', 'parameter_sha256', 'pool'):
        with pytest.raises(ValueError, match='mismatch'):
            validate_pair(pe, sp | {key: 'broken'})
    for records in (sp['records'][:-1], sp['records'][:-1]+[sp['records'][0]]):
        with pytest.raises(ValueError, match='missing or duplicate'):
            validate_pair(pe, sp | {'records': records})
    season = copy.deepcopy(pe)
    season['protocol']['dates'] = ['2020-01-%02d' % i for i in range(1, 9)]
    with pytest.raises(ValueError, match='seasonal'):
        validate_pair(season, copy.deepcopy(season) | {'dycore': 'speedy'})


def test_finite_score_path_and_failed_case_is_not_a_survivor_mean(tmp_path):
    from evaluations.wb_orchestrator import ForecastCase
    from evaluations.wb_regrid import wb2_grid
    lat, lon = wb2_grid(1.5)
    target = np.ones((len(lat), len(lon)))
    valid = np.ones_like(target, bool)
    fields = {k: target for k in FIELDS}
    masks = {k: valid for k in FIELDS}
    cases = [ForecastCase(None, {lead: {'fields': fields, 'valid': masks} for lead in LEADS}) for _ in range(8)]
    case_dir, result_dir = tmp_path/'cases', tmp_path/'results'
    case_dir.mkdir(); result_dir.mkdir()
    (case_dir/'cases.pkl').write_bytes(pickle.dumps(cases, protocol=5))
    pe, sp = _arms()
    pe['protocol']['cases_file_sha256'] = sha(case_dir/'cases.pkl')
    sp['protocol'] = copy.deepcopy(pe['protocol'])
    for arm, row, value in [('spectral_pe', pe, 2.), ('speedy', sp, 3.)]:
        folder = result_dir/arm
        folder.mkdir()
        np.savez_compressed(folder/'fields.npz',
            **{f'field_{k}': target*value for k in FIELDS},
            **{f'valid_{k}': valid for k in FIELDS})
        for entry in row['records']:
            entry.update(fields_file='fields.npz', fields_sha256=sha(folder/'fields.npz'))
        (folder/'forecast.json').write_text(json.dumps(row))
    args = SimpleNamespace(results=result_dir, cases=case_dir, out=tmp_path/'merged.json')
    merge(args)
    result = json.loads(args.out.read_text())
    assert result['aggregate']['spectral_pe']['6']['mean_rmse']['t850'] == pytest.approx(1.)
    assert result['aggregate']['speedy']['120']['mean_rmse']['ps'] == pytest.approx(2.)
    # One failed case remains a recorded failed row; seven survivors cannot
    # become the nominal eight-start 24h score.
    sp['records'][1]['status'] = 'BLOW_UP'
    (result_dir/'speedy'/'forecast.json').write_text(json.dumps(sp))
    merge(args)
    result = json.loads(args.out.read_text())
    assert result['aggregate']['speedy']['24']['n_finite'] == 7
    assert result['aggregate']['speedy']['24']['mean_rmse'] is None
    assert len(result['records']) == 48
    assert not result['aggregate']['spectral_pe']['24']['all_common_support']

    # A degenerate pressure-level mask must not erase a valid surface-pressure
    # score. The existing scorer warns and returns NaN for only that field.
    for row in (pe, sp):
        for entry in row['records']:
            entry['status'] = 'FINITE'
    for arm, row, value in [('spectral_pe', pe, 2.), ('speedy', sp, 3.)]:
        path = result_dir/arm/'fields.npz'
        np.savez_compressed(path,
            **{f'field_{k}': target*value for k in FIELDS},
            **{f'valid_{k}': (np.zeros_like(valid) if k == 't850' else valid) for k in FIELDS})
        for entry in row['records']:
            entry['fields_sha256'] = sha(path)
        (result_dir/arm/'forecast.json').write_text(json.dumps(row))
    with pytest.warns(RuntimeWarning, match='no valid'):
        merge(args)
    result = json.loads(args.out.read_text())
    assert result['aggregate']['speedy']['6']['by_field']['t850']['mean_rmse'] is None
    assert result['aggregate']['speedy']['6']['by_field']['ps']['mean_rmse'] == pytest.approx(2.)


def test_real_immutable_field_codec_preserves_payload_and_every_metadata_slot(tmp_path):
    from legoesm.core.field import Field
    original = [dict(T=Field(np.arange(6, dtype=np.float32).reshape(2, 3), name='T',
        dims=('lat', 'level'), units='K', long_name='temperature', staggering='edge'))]
    path = tmp_path/'field.pkl'
    path.write_bytes(pickle.dumps(original, protocol=5))
    with pytest.raises(AttributeError, match='immutable'):
        pickle.loads(path.read_bytes())
    restored = load_cases(path)
    assert type(restored[0]['T']) is Field
    assert restored[0]['T'].tree_flatten()[1] == original[0]['T'].tree_flatten()[1]
    assert tree_sha(restored) == tree_sha(original)
    with pytest.raises(AttributeError, match='immutable'):
        restored[0]['T'].data = np.zeros((2, 3))
    broken = [dict(T=restored[0]['T'].replace(data=restored[0]['T'].data+1.))]
    assert tree_sha(broken) != tree_sha(original)
