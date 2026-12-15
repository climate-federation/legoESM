#!/usr/bin/env python
"""Round-2 observer and CPU controls; the existing evaluator is unchanged.

Run prepare/finalize on SLURM CPU and score on SLURM GPU. See the committed
sfno_dycore_round2_protocol.md for the registered analysis and limitations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

EVALUATOR = Path(__file__).with_name('evaluate_sfno_dycore_emulator.py')
SETS = ('new_validation', 'val_dTm4', 'val_dTm2', 'val_dTp2', 'val_dTp4')
RUNS = (('no_shift', 'small_gauss384_single', 'epoch_0059.eqx'),
        ('shifts', 'small_gauss384_single_shifts', 'epoch_0041.eqx'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def store_digest(path):
    """Content identity includes every relative file name and its bytes."""
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob('*')) if p.is_file()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def prepare(root, base):
    root.mkdir(exist_ok=False)
    manifest = {'source_sha': subprocess.check_output(
        ['git', '-c', 'safe.directory=*', 'rev-parse', 'HEAD'], text=True).strip(),
        'evaluator_sha256': digest(EVALUATOR), 'runs': {}, 'sets': {}}
    for label, name, checkpoint in RUNS:
        source, view = base / 'emu_runs' / name, root / 'runs' / label
        view.mkdir(parents=True)
        files = ['run.json', 'stats.npz', 'metrics.jsonl', checkpoint]
        for filename in files:
            shutil.copyfile(source / filename, view / filename)
            (view / filename).chmod(0o444)
        view.chmod(0o555)
        manifest['runs'][label] = {'source': str(source), 'checkpoint': checkpoint,
                                  'files': {f: digest(view / f) for f in files}}
    run = json.loads((root / 'runs/no_shift/run.json').read_text())
    for name in SETS:
        source = (Path(run['data']) if name == 'new_validation' else
                  base / f'c192_l64_3h_heat_exact_dT{name[-2:]}_valyears_gauss384')
        stores = ([source / n for n in run['validation']] if name == 'new_validation'
                  else sorted(source.glob('*.zarr')))
        assert len(stores) == 23 and len({p.resolve() for p in stores}) == 23
        view = root / 'data' / name
        view.mkdir(parents=True)
        (view / 'grid_static.npz').symlink_to(source / 'grid_static.npz')
        for p in stores:
            (view / p.name).symlink_to(p.resolve(), target_is_directory=True)
        view.chmod(0o555)
        manifest['sets'][name] = {'grid_sha256': digest(source / 'grid_static.npz'),
                                 'stores': {str(p.resolve()): store_digest(p) for p in sorted(stores)}}
        print(f'[HASHED] {name}: {len(stores)} starts', flush=True)
    write_json(root / 'manifest.json', manifest)
    (root / 'manifest.json').chmod(0o444)
    print('[COMPLETE] sealed checkpoint/data views and content manifest', flush=True)


class SumObserver:
    """Read only the evaluator frame, after its existing per-start sum update."""

    def __init__(self, code, line):
        self.code, self.line = code, line
        self.totals, self.stores = [], []
        self.weights = None

    def __call__(self, frame, event, arg):
        if frame.f_code is not self.code:
            return None
        if event == 'line' and frame.f_lineno == self.line:
            self.totals.append(frame.f_locals['sums'].copy())
            self.stores.append(str(frame.f_locals['store'].resolve()))
            self.weights = frame.f_locals['lat_w'].copy()
        return self


def score(root, label, name):
    spec = importlib.util.spec_from_file_location('round2_evaluator', EVALUATOR)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    manifest = json.loads((root / 'manifest.json').read_text())
    assert digest(EVALUATOR) == manifest['evaluator_sha256']
    run = root / 'runs' / label
    for f, h in manifest['runs'][label]['files'].items():
        assert digest(run / f) == h
    # This line executes immediately AFTER sums += [...] in the unchanged scorer.
    lines = EVALUATOR.read_text().splitlines()
    line, = [i + 1 for i, s in enumerate(lines) if s.strip().startswith('ps_err.append(')]
    observer = SumObserver(ev.main.__code__, line)
    out = root / 'scores' / label / name
    sys.settrace(observer)
    try:
        ev.main(['--run', str(run), '--out-dir', str(out), '--split', 'all',
                 '--data', str(root / 'data' / name), '--hours', '3',
                 '--timing-calls', '2', '--precision', 'single'])
    finally:
        sys.settrace(None)
    assert observer.stores == sorted(manifest['sets'][name]['stores'])
    totals = np.asarray(observer.totals)
    increments = np.diff(totals, axis=0, prepend=np.zeros_like(totals[:1]))
    np.savez(out / 'per_start.npz', sums=increments, stores=observer.stores,
             lat_weights=observer.weights)
    print(f'[CAPTURED] {label}/{name}: {len(increments)} starts', flush=True)


def paired_bootstrap(a, b, draws):
    """Pooled RMSE difference B-A, preserving sample and channel pairing."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError('paired support differs')
    def delta(weights):
        return (np.sqrt((weights @ b[:, 1]) / (weights @ b[:, 0]))
                - np.sqrt((weights @ a[:, 1]) / (weights @ a[:, 0])))
    counts = np.asarray([(draws == i).sum(axis=1) for i in range(len(a))]).T
    return delta(np.ones((1, len(a))))[0], np.percentile(delta(counts), [2.5, 97.5], axis=0)


def coverage_sums(valid, lat_w):
    """Broadcast sums before division; retain the evaluator's fp64 accumulator."""
    return np.asarray([(w[:, None, None] * valid).sum((0, 1))
                       for w in (lat_w, lat_w.astype(np.float64))], dtype=np.float64)


def coverage_weights(valid, lat_w):
    """One-start coverage with float64 accumulated sums, as in the evaluator."""
    sums = coverage_sums(valid, lat_w)
    return [sums[i] / (1 * w.sum() * valid.shape[1])
            for i, w in enumerate((lat_w, lat_w.astype(np.float64)))]


def finalize(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    spec = importlib.util.spec_from_file_location('round2_evaluator', EVALUATOR)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    tr = ev._trainer()
    rows, coverage, checks, legacy_checks = [], {}, {}, {}
    for name in SETS:
        entry = manifest['sets'][name]
        view = root / 'data' / name
        assert digest(view / 'grid_static.npz') == entry['grid_sha256']
        for p, h in entry['stores'].items():
            assert store_digest(Path(p)) == h, f'source changed: {p}'
        paths = [root / 'scores' / label / name for label, _, _ in RUNS]
        scores = [json.loads((p / 'scores.json').read_text()) for p in paths]
        captures = [np.load(p / 'per_start.npz') for p in paths]
        assert np.array_equal(captures[0]['stores'], captures[1]['stores'])
        assert list(captures[0]['stores']) == sorted(entry['stores'])
        assert scores[0]['rmse_persistence'] == scores[1]['rmse_persistence']
        names = list(scores[0]['rmse'])
        for cap, score_, (_, original, _) in zip(captures, scores, RUNS):
            sums = cap['sums'].sum(axis=0)
            for j, key in ((1, 'rmse'), (2, 'rmse_persistence')):
                np.testing.assert_allclose(np.sqrt(sums[j] / sums[0]),
                                           list(score_[key].values()), rtol=1e-12, atol=0)
            legacy_root = Path(manifest['runs']['no_shift' if original == RUNS[0][1] else 'shifts']['source'])
            legacy = legacy_root / ('eval' if original == RUNS[0][1] else 'eval_interim/epoch_0039') / name / 'scores.json'
            if not (original == RUNS[1][1] and name == 'new_validation'):
                old = json.loads(legacy.read_text())
                current = np.asarray(list(score_['rmse'].values()))
                historical = np.asarray(list(old['rmse'].values()))
                error = np.abs(current - historical)
                passed = bool(np.all(error <= 1e-12 * np.abs(historical)))
                label = 'no_shift' if original == RUNS[0][1] else 'shifts'
                legacy_checks[f'{label}/{name}'] = {
                    'pass_rtol_1e_12_atol_0': passed, 'path': str(legacy),
                    'sha256': digest(legacy), 'channels': names,
                    'fresh_rmse': current.tolist(), 'legacy_rmse': historical.tolist(),
                    'absolute_difference': error.tolist(),
                    'persistence_identical': score_['rmse_persistence'] == old['rmse_persistence']}
                if not passed:
                    print(f'[LEGACY_MISMATCH] {label}/{name}: max absolute RMSE difference '
                          f'{error.max():.16g}; strict reproduction FAILED', flush=True)
        a, b = [c['sums'] for c in captures]
        draws = np.random.default_rng(20261215).integers(0, len(a), size=(10000, len(a)))
        delta, ci = paired_bootstrap(a, b, draws)
        for i, channel in enumerate(names):
            rows.append([name, 23, channel, scores[0]['rmse'][channel], scores[1]['rmse'][channel],
                         delta[i], ci[0, i], ci[1, i]])
        lat_w = captures[0]['lat_weights']
        controls = []
        for store in captures[0]['stores']:
            x, y = tr.load_pair(Path(str(store)))
            valid = np.isfinite(x) & np.isfinite(y)
            controls.append(coverage_sums(valid, lat_w))
        numerators = np.sum(controls, axis=0, dtype=np.float64)
        low, high = [numerators[i] / (len(controls) * w.sum() * scores[0]['grid'][1])
                     for i, w in enumerate((lat_w, lat_w.astype(np.float64)))]
        np.testing.assert_allclose(low, list(scores[0]['scored_area_fraction'].values()), rtol=1e-12, atol=0)
        np.testing.assert_allclose(high[0], 1.0, rtol=0, atol=1e-12)
        valid = np.ones((len(lat_w), scores[0]['grid'][1], 1), dtype=bool)
        full = coverage_weights(valid, lat_w)[1][0]
        valid[0, 0, 0] = False
        missing = coverage_weights(valid, lat_w)[1][0]
        expected = float(lat_w[0]) / (lat_w.astype(np.float64).sum() * valid.shape[1])
        np.testing.assert_allclose(full - missing, expected, rtol=1e-7, atol=1e-15)
        assert missing < full
        coverage[name] = {'channels': names, 'float32': low.tolist(), 'float64': high.tolist(),
                          'planted_missing_cell': {'full': full, 'missing': missing, 'expected_drop': expected}}
        checks[name] = 'content unchanged; current aggregate reproduction; paired support; CPU coverage controls PASS (legacy separately recorded)'
        print(f'[CHECKED] {name}: ps coverage fp32={low[0]:.16g}, fp64={high[0]:.16g}', flush=True)
    with (root / 'bootstrap.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['set', 'n_samples', 'channel', 'no_shift_rmse', 'shift_rmse', 'delta_B_minus_A', 'ci95_low', 'ci95_high'])
        writer.writerows(rows)
    write_json(root / 'coverage.json', coverage)
    write_json(root / 'checks.json', {'checks': checks, 'legacy_reproduction': legacy_checks,
               'analysis_source_sha': subprocess.check_output(
                   ['git', '-c', 'safe.directory=*', 'rev-parse', 'HEAD'], text=True).strip(),
               'analysis_sha256': digest(Path(__file__)), 'numpy_version': np.__version__,
               'seed': 20261215, 'draws': 10000,
               'interval': 'pointwise paired percentile 95%; whole-start resampling',
               'review': 'UNREVIEWED / PROVISIONAL', 'manifest_sha256': digest(root / 'manifest.json')})
    print(f'[COMPLETE] {len(rows)} bootstrap rows; current-score controls passed; '
          'legacy reproduction failures retained in checks.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['prepare', 'score', 'finalize'])
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--base', type=Path)
    ap.add_argument('--label', choices=[r[0] for r in RUNS])
    ap.add_argument('--set', dest='name', choices=SETS)
    args = ap.parse_args()
    if args.mode == 'prepare':
        prepare(args.root, args.base)
    elif args.mode == 'score':
        score(args.root, args.label, args.name)
    else:
        finalize(args.root)


if __name__ == '__main__':
    main()
