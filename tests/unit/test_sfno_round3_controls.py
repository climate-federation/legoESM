"""Round-3 manifest and repeat instrument controls with planted violations."""
from copy import deepcopy
import numpy as np
import pytest
from scripts.validate import sfno_round3_controls as controls


def test_candidate_exact_counts_spacing_years_hours_and_planted_violations():
    dates = controls.candidate_dates()
    rows = [dict(start=str(t), split='train', shift_k=0) for t in dates]
    gaps = controls.validate_dates(rows)
    assert len(dates) == 10000 and gaps.min() >= 48
    from collections import Counter
    for labels in ([str(t)[:4] for t in dates], [str(t)[11:13] for t in dates]):
        c = Counter(labels)
        assert max(c.values()) - min(c.values()) <= 1
    assert len(Counter(str(t)[11:13] for t in dates)) == 24
    assert set(Counter((int(str(t)[5:7]) % 12) // 3 for t in dates).values()) == {2500}
    months = Counter(str(t)[5:7] for t in dates)
    assert max(months.values()) - min(months.values()) <= 1
    shifts = controls.shifted_dates(dates)
    assert len(set(str(t) for a in shifts.values() for t in a)) == 200
    for shift, selected in shifts.items():
        assert len(selected) == 50 and set(selected) <= set(dates)
        assert len({str(t)[:4] for t in selected}) == 50
        for labels in ([str(t)[11:13] for t in selected],
                       [(int(str(t)[5:7]) % 12) // 3 for t in selected]):
            c = Counter(labels)
            assert max(c.values()) - min(c.values()) <= 1
        assert len({str(t)[11:13] for t in selected}) == 24
    for change in ('leakage', 'short_gap', 'duplicate', 'boundary', 'orphan'):
        bad = deepcopy(rows)
        if change == 'leakage':
            bad[0]['start'] = '1958-06-01T00'
        elif change == 'short_gap':
            bad[1]['start'] = str(dates[0] + np.timedelta64(24, 'h'))
        elif change == 'duplicate':
            bad[1] = bad[0]
        elif change == 'boundary':
            bad[0]['start'] = '1940-01-01T00'
        else:
            bad[0]['shift_k'] = 2
        with pytest.raises(ValueError):
            controls.validate_dates(bad)


def score():
    return dict(checkpoint='epoch_0041.eqx', epoch=41, data='sealed', split='all',
                n_samples=23, grid=[384, 768], device='cuda:0', sh_env={},
                precision='single', trained_in='single', scored_area_fraction={'ps': 1.0},
                rmse_persistence={'ps': 10.0}, rmse={'ps': 2.0})


def test_repeat_detects_nonzero_floor_and_refuses_changed_protocol():
    a, b, old = score(), score(), score()
    old['rmse']['ps'] += 0.125
    rows = controls.repeat_comparison(a, b, old, a)
    assert rows[0]['abs_difference'] == 0
    assert not rows[0]['repeat_at_least_legacy']
    b['rmse']['ps'] += 0.25
    rows = controls.repeat_comparison(a, b, old, a)
    assert rows[0]['abs_difference'] == 0.25
    assert rows[0]['repeat_at_least_legacy'] and not rows[0]['strict_replay_pass']
    for key, value in (('checkpoint', 'other'), ('data', 'other'), ('n_samples', 24),
                       ('precision', 'double'), ('rmse_persistence', {'ps': 11.0}),
                       ('scored_area_fraction', {'ps': 0.5}), ('grid', [2, 2])):
        bad = {**b, key: value}
        with pytest.raises(ValueError, match='protocol'):
            controls.repeat_comparison(a, bad, old, a)
    for value in (0, np.nan, np.inf):
        bad = deepcopy(b)
        bad['rmse']['ps'] = value
        with pytest.raises(ValueError):
            controls.repeat_comparison(a, bad, old, a)


def test_source_directory_audit_preserves_missing_and_unmeasured(tmp_path, monkeypatch):
    present, missing, link = [tmp_path / s for s in ('present.grb', 'missing.grb', 'link.grb')]
    present.write_bytes(b'not real weather data')
    link.symlink_to(present)
    rows = {r['path']: r for r in controls.source_existence([present, missing, link])}
    assert rows[str(present)]['exists'] is True
    assert rows[str(missing)]['exists'] is False
    assert rows[str(link)]['exists'] is None
    assert rows[str(link)]['unmeasured_reason']
    # No success if the source cannot actually be inventoried.
    def denied(path):
        raise PermissionError('planted unreadable archive')
    monkeypatch.setattr(controls.os, 'scandir', denied)
    assert controls.source_existence([present])[0]['exists'] is None


def test_v2_v3_metadata_hashes_detect_changes_and_refuse_empty(tmp_path):
    with pytest.raises(ValueError, match='no Zarr metadata'):
        controls.metadata_hashes(tmp_path)
    (tmp_path / 'zarr.json').write_text('{"zarr_format": 3}')
    (tmp_path / '.zattrs').write_text('{"units": "m"}')
    # Field chunks are not part of this metadata-only inventory.
    (tmp_path / 'chunk').write_bytes(b'weather data placeholder')
    a = controls.metadata_hashes(tmp_path)
    assert set(a) == {'zarr.json', '.zattrs'}
    (tmp_path / 'zarr.json').write_text('{"zarr_format": 3, "attributes": {"changed": true}}')
    b = controls.metadata_hashes(tmp_path)
    assert a['zarr.json'] != b['zarr.json'] and a['.zattrs'] == b['.zattrs']
