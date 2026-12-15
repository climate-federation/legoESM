#!/usr/bin/env python
"""CPU-only round-3 date manifest, repeat audit and review figures.

Inference uses the unchanged frozen evaluator directly; this module never runs
inference, generation or training. See sfno_dycore_round3_protocol.md.
"""
from __future__ import annotations

import argparse
import calendar
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from scripts.run import train_sfno_dycore_emulator as trainer
from scripts.data import prep_levante_era5_ic as prep
from scripts.validate import evaluate_sfno_dycore_emulator as evaluator
from scripts.validate.sfno_round2_controls import digest, store_digest, write_json
from scripts.plot.compare_sfno_dycore_emulators import UNITS

SHIFTS = (-4, -2, 2, 4)


def split_of(t):
    year = int(str(t)[:4])
    return ('validation' if year in trainer.VALIDATION_YEARS else
            'test' if year in trainer.TEST_YEARS else 'train')


def candidate_dates():
    """Exactly 10,000 starts, balanced years/months/hours, >=48 h apart."""
    years = [y for y in range(1940, 2024) if split_of(str(y)) == 'train']
    dates = []
    omitted = 0
    season_months = ((11, 0, 1), (2, 3, 4), (5, 6, 7), (8, 9, 10))
    for yi, year in enumerate(years):
        n = (yi + 1) * 10000 // len(years) - yi * 10000 // len(years)
        counts = np.full(12, -(-n // 12))
        if counts.sum() != n:
            assert counts.sum() - n == 1
            # 32 years have 131 rather than 132 starts: omit eight starts
            # per season, cycling its three months (exactly 2500/season).
            counts[season_months[omitted % 4][(omitted // 4) % 3]] -= 1
            omitted += 1
        for m, count in enumerate(counts, 1):
            month = np.datetime64(f'{year:04d}-{m:02d}-01T00', 'h')
            end = month + np.timedelta64(calendar.monthrange(year, m)[1] * 24, 'h')
            lo, hi = month + np.timedelta64(72, 'h'), end - np.timedelta64(72, 'h')
            for j, target in enumerate(np.linspace(lo.astype(int), hi.astype(int), count)):
                hour = len(dates) % 24
                t = int(round((target - hour) / 24)) * 24 + hour
                floor = int(lo.astype(int))
                if dates:
                    floor = max(floor, dates[-1].astype(int) + 48)
                # Successive desired hours differ by one modulo 24, so their
                # minimum legal separation is 49 h. Reserve that room for
                # every remaining start, then project onto this hour's lattice.
                ceiling = int(hi.astype(int)) - 49 * (count - j - 1)
                first = -(-(floor - hour) // 24) * 24 + hour
                last = (ceiling - hour) // 24 * 24 + hour
                if first > last:
                    raise ValueError('monthly date allocation exhausted')
                t = min(max(t, first), last)
                dates.append(np.datetime64(int(t), 'h'))
    return np.asarray(dates)


def validate_dates(rows):
    """Unique split/shift/date keys, inherited splits and separated parents."""
    keys = [(r['split'], r['shift_k'], r['start']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate split/shift/start')
    for r in rows:
        if r['split'] != split_of(r['start']):
            raise ValueError('year split leakage')
        if r['split'] == 'train':
            t = np.datetime64(r['start'], 'h')
            year = t.astype('datetime64[Y]').astype('datetime64[h]')
            next_year = (t.astype('datetime64[Y]') + 1).astype('datetime64[h]')
            if min(int((t - year) / np.timedelta64(1, 'h')),
                   int((next_year - t) / np.timedelta64(1, 'h')) - 3) < 48:
                raise ValueError('training boundary exclusion')
    times = sorted({np.datetime64(r['start'], 'h') for r in rows})
    gaps = np.diff(np.asarray(times)).astype('timedelta64[h]').astype(int)
    if len(gaps) and gaps.min() < 48:
        raise ValueError('parent spacing below 48 h')
    parents = {r['start'] for r in rows if r['split'] == 'train' and r['shift_k'] == 0}
    if any(r['start'] not in parents for r in rows if r['split'] == 'train' and r['shift_k']):
        raise ValueError('shift lacks unshifted training parent')
    return gaps


def shifted_dates(dates):
    """50 distinct parents/shift: 24-hour and season quotas, unique years.

    Use scipy's existing assignment solver rather than implement a matching
    algorithm. Each slot fixes an hour/season; a year can fill only one slot
    per shift. Previously used parent timestamps cannot be selected again.
    """
    from scipy.optimize import linear_sum_assignment
    years = np.array([int(str(t)[:4]) for t in dates])
    months = np.array([int(str(t)[5:7]) for t in dates])
    hours = np.array([int(str(t)[11:13]) for t in dates])
    seasons = (months % 12) // 3
    unique_years = np.unique(years)
    used, year_use, result = set(), Counter(), {}
    for j, shift in enumerate(SHIFTS):
        costs = np.full((50, len(unique_years)), np.inf)
        choices = {}
        for slot in range(50):
            hour, season = (slot + j * 6) % 24, (slot + j) % 4
            target = slot * (len(dates) - 1) / 49
            candidates = np.flatnonzero((hours == hour) & (seasons == season))
            for yi, year in enumerate(unique_years):
                available = [i for i in candidates if years[i] == year and i not in used]
                if available:
                    i = min(available, key=lambda i: abs(i - target))
                    choices[slot, yi] = i
                    costs[slot, yi] = year_use[int(year)] * len(dates) + abs(i - target)
        slots, assigned = linear_sum_assignment(costs)
        indices = [choices[s, y] for s, y in zip(slots, assigned)]
        assert len(indices) == 50
        used.update(indices)
        year_use.update(int(years[i]) for i in indices)
        result[shift] = np.sort(dates[indices])
    return result


def write_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_existence(paths):
    """Batch directory entries; never follow 70,001 individual archive links.

    Regular files are present, absent names are missing. Symlink targets and
    unreadable directories remain UNMEASURED, not silently counted as files.
    This is still only a name/type audit, not an hourly/content verification.
    """
    by_dir = defaultdict(list)
    for path in paths:
        by_dir[path.parent].append(path)
    rows = []
    for directory, selected in sorted(by_dir.items()):
        try:
            with os.scandir(directory) as entries:
                kinds = {e.name: ('symlink' if e.is_symlink() else
                                 'regular' if e.is_file(follow_symlinks=False) else 'other')
                         for e in entries}
            error = ''
        except FileNotFoundError:
            kinds, error = {}, ''
        except OSError as exc:
            kinds, error = {}, str(exc)
        for path in sorted(selected):
            kind = kinds.get(path.name, 'absent')
            exists = None if error or kind == 'symlink' else kind == 'regular'
            rows.append(dict(path=str(path), exists=exists, entry_type=kind,
                             unmeasured_reason=error or ('symlink target not read' if kind == 'symlink' else '')))
        print(f'[SOURCE_DIRECTORY] {directory}: {len(selected)} requested names', flush=True)
    return rows


def metadata_hashes(store):
    """Hash Zarr v2/v3 metadata including relative names; never field chunks."""
    names = {'.zattrs', '.zarray', '.zgroup', '.zmetadata', 'zarr.json'}
    files = [p for p in store.rglob('*') if p.name in names and p.is_file()]
    if not files:
        raise ValueError(f'no Zarr metadata in {store}')
    return {str(p.relative_to(store)): digest(p) for p in sorted(files)}


def date_manifest(root, base):
    dates = candidate_dates()
    rows = [dict(split='train', shift_k=0, start=str(t), source_paths=[]) for t in dates]
    for shift, parents in shifted_dates(dates).items():
        rows += [dict(split='train', shift_k=shift, start=str(t), source_paths=[]) for t in parents]
    held = {}
    inventory = {}
    for shift in (0, *SHIFTS):
        suffix = '' if shift == 0 else f'_dT{"m" if shift < 0 else "p"}{abs(shift)}'
        for variant in ('', '_valyears'):
            directory = base / f'c192_l64_3h_heat_exact{suffix}{variant}_gauss384'
            if not directory.exists():
                if shift == 0 and variant == '_valyears':
                    continue  # no such legacy directory; recorded explicitly below
                raise FileNotFoundError(directory)
            inventory[str(directory)] = sorted(p.name for p in directory.glob('*.zarr'))
            for name in inventory[str(directory)]:
                t = name.removesuffix('.zarr')
                split = split_of(t)
                if split == 'train':
                    continue
                key = (split, shift, t)
                entry = held.setdefault(key, dict(split=split, shift_k=shift, start=t,
                                                 source_paths=[]))
                entry['source_paths'].append(str((directory / name).resolve()))
    rows += [held[k] for k in sorted(held)]
    gaps = validate_dates(rows)
    split_by_time = {np.datetime64(r['start'], 'h'): r['split'] for r in rows}
    times = sorted(split_by_time)
    cross_split_gaps = [int((b - a) / np.timedelta64(1, 'h')) for a, b in zip(times, times[1:])
                        if split_by_time[a] != split_by_time[b]]
    assert len(dates) == 10000
    assert Counter(r['shift_k'] for r in rows if r['split'] == 'train') == {
        0: 10000, -4: 50, -2: 50, 2: 50, 4: 50}
    # Existence audit only: do not infer hourly content/level coverage from a file name.
    source_paths = set()
    for t in dates:
        y, m, d = map(int, str(t)[:10].split('-'))
        for kind, codes in (('pl', (129, 130, 131, 132, 133)), ('sf', (134, 235))):
            for code in codes:
                # Reuse the prep driver's source resolver rather than duplicate its layout.
                source_paths.add(prep._grib_path(code, y, m, kind=kind, day=d))
    source_paths.add(prep._grib_path(129, 1940, 1, kind='inv'))
    print('[SOURCE] batched directory existence audit', flush=True)
    sources = source_existence(source_paths)
    write_csv(root / 'era5_source_existence.csv', sources)
    counts = []
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['split']}/dT{r['shift_k']:+d}"].append(r['start'])
    for group, values in groups.items():
        for dimension, labels in (
                ('year', [v[:4] for v in values]),
                ('month', [v[5:7] for v in values]),
                ('hour_utc', [v[11:13] for v in values]),
                ('season', [('DJF', 'MAM', 'JJA', 'SON')[(int(v[5:7]) % 12) // 3] for v in values])):
            counts += [dict(group=group, dimension=dimension, bin=k, count=n)
                       for k, n in sorted(Counter(labels).items())]
    write_csv(root / 'date_counts.csv', counts)
    train_counts = {d: [r['count'] for r in counts if r['group'] == 'train/dT+0'
                       and r['dimension'] == d] for d in ('year', 'month', 'hour_utc', 'season')}
    assert max(train_counts['year']) - min(train_counts['year']) <= 1
    assert max(train_counts['hour_utc']) - min(train_counts['hour_utc']) <= 1
    assert train_counts['season'] == [2500] * 4
    assert max(train_counts['month']) - min(train_counts['month']) <= 1
    manifest = dict(rows=rows, existing_directory_listings=inventory,
                    absent_legacy_base_valyears=True,
                    source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    script_sha256=digest(Path(__file__)),
                    source_existence_only=True,
                    source_missing=sum(r['exists'] is False for r in sources),
                    source_unmeasured=sum(r['exists'] is None for r in sources),
                    n_source_files=len(sources), counts_train=train_counts,
                    min_cross_split_start_gap_hours=min(cross_split_gaps),
                    min_cross_split_window_clearance_hours=min(cross_split_gaps) - 3,
                    unique_parent_gap_hours=dict(min=int(gaps.min()), max=int(gaps.max()),
                                                 quantiles=np.quantile(gaps, [0, .25, .5, .75, 1]).tolist()),
                    metadata_hashes={p: metadata_hashes(Path(p))
                                     for r in held.values() for p in r['source_paths']})
    write_json(root / 'dates.json', manifest)
    write_csv(root / 'dates.csv', [{**r, 'source_paths': '|'.join(r['source_paths'])} for r in rows])
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(18, 11), constrained_layout=True)
    categories = [('train', [0]), ('train', list(SHIFTS)), ('held-out', [0, *SHIFTS])]
    for axrow, (split, shifts) in zip(axes, categories):
        subset = [r for r in rows if (r['split'] == split if split != 'held-out'
                                     else r['split'] != 'train') and r['shift_k'] in shifts]
        for ax, dim in zip(axrow[:3], ('year', 'month', 'hour_utc')):
            for j, group in enumerate(sorted({f"{r['split']}/dT{r['shift_k']:+d}" for r in subset})):
                c = [r for r in counts if r['group'] == group and r['dimension'] == dim]
                bins = (range(1940, 2024) if dim == 'year' else
                        range(1, 13) if dim == 'month' else range(24))
                values = {int(r['bin']): r['count'] for r in c}
                ax.plot(list(bins), [values.get(k, 0) for k in bins], '.-',
                        color=evaluator.OKABE_ITO[j % len(evaluator.OKABE_ITO)], label=group)
            ax.set(xlabel=dim.replace('_', ' '), ylabel='starts (count)')
        unique = np.unique([np.datetime64(r['start'], 'h') for r in subset])
        local_gaps = np.diff(unique).astype('timedelta64[h]').astype(int)
        days = local_gaps / 24
        bins = np.geomspace(days.min(), days.max() * 1.001, 31)
        axrow[3].hist(days, bins=bins, color=evaluator.OKABE_ITO[0])
        axrow[3].set_xscale('log')
        axrow[3].set(xlabel='unique-parent gap (days)', ylabel='gaps (count)')
        axrow[0].set_title(f'{split}, shifts={shifts}, N={len(subset)}')
        axrow[2].legend(fontsize=6, ncol=2)
    fig.suptitle('SFNO round 3 candidate dates: 10,000 base + 200 shifted training; existing held-out')
    fig.savefig(root / 'date_manifest.png', dpi=140)
    fig.savefig(root / 'date_manifest.pdf')
    plt.close(fig)
    print(f'[DATES] {len(rows)} entries; train=10200; min parent gap={gaps.min()} h; '
          f'missing source paths={manifest["source_missing"]}; '
          f'unmeasured source paths={manifest["source_unmeasured"]}', flush=True)


def repeat_comparison(a, b, historical, round2):
    for key in ('checkpoint', 'epoch', 'data', 'split', 'n_samples', 'grid', 'device',
                'sh_env', 'precision', 'trained_in', 'scored_area_fraction', 'rmse_persistence'):
        if a[key] != b[key] or a[key] != round2[key]:
            raise ValueError(f'repeat protocol differs: {key}')
    if list(a['rmse']) != list(b['rmse']) or list(a['rmse']) != list(historical['rmse']):
        raise ValueError('repeat channels differ')
    rows = []
    for c, x in a['rmse'].items():
        y = b['rmse'][c]
        if not (np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0):
            raise ValueError('nonfinite or zero repeat RMSE')
        d = abs(y - x)
        legacy = abs(round2['rmse'][c] - historical['rmse'][c])
        rows.append(dict(channel=c, unit=UNITS[c.rstrip('0123456789')], repeat1=x, repeat2=y,
                         abs_difference=d, relative_difference=d / abs(x),
                         legacy_abs_difference=legacy,
                         repeat_at_least_legacy=d >= legacy,
                         strict_replay_pass=d <= 1e-12 * abs(x)))
    return rows


def repeat_audit(root, r2):
    a, b = [json.loads((root / f'repeat_{j}/scores.json').read_text()) for j in (1, 2)]
    old = json.loads((r2 / 'checks.json').read_text())['legacy_reproduction']
    # Historical file remains the exact pinned source used by round 2.
    entry = old['shifts/val_dTm2']
    historical_path = Path(entry['path'])
    assert digest(historical_path) == entry['sha256']
    historical = json.loads(historical_path.read_text())
    fresh = json.loads((r2 / 'scores/shifts/val_dTm2/scores.json').read_text())
    rows = repeat_comparison(a, b, historical, fresh)
    manifest = json.loads((r2 / 'manifest.json').read_text())
    for f, h in manifest['runs']['shifts']['files'].items():
        assert digest(r2 / 'runs/shifts' / f) == h
    selected = manifest['sets']['val_dTm2']
    assert digest(r2 / 'data/val_dTm2/grid_static.npz') == selected['grid_sha256']
    for p, h in selected['stores'].items():
        assert store_digest(Path(p)) == h, f'content changed: {p}'
    for kind, location in [('run/train', 'run/train'), ('validate/evaluate', 'validate/evaluate')]:
        path = root / f'frozen/scripts/{location}_sfno_dycore_emulator.py'
        expected = subprocess.check_output(
            ['git', 'show', f'08deb94d1d:scripts/{kind}_sfno_dycore_emulator.py'])
        import hashlib
        assert digest(path) == hashlib.sha256(expected).hexdigest()
    write_csv(root / 'repeat_differences.csv', rows)
    write_json(root / 'repeat_audit.json', dict(
        rows=rows, all_exact=all(r['abs_difference'] == 0 for r in rows),
        data_hashes_match_round2=True,
        data_hash_timing='Post-repeat verification against R2 pre/post content pins; no new pre-repeat data read',
        n_samples=a['n_samples'], checkpoint=a['checkpoint'], device=a['device'],
        scores_sha256={f'repeat_{j}': digest(root / f'repeat_{j}/scores.json') for j in (1, 2)}))
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for ax, var in zip(axes.flat, UNITS):
        data = [r for r in rows if r['channel'].rstrip('0123456789') == var]
        ax.plot(range(len(data)), [r['abs_difference'] for r in data], 'o-',
                color=evaluator.OKABE_ITO[0], label='fresh repeat difference')
        ax.plot(range(len(data)), [r['legacy_abs_difference'] for r in data], 's-',
                color=evaluator.OKABE_ITO[1], label='R2 vs historical difference')
        ax.set(title=var, xlabel='channel index (file order)', ylabel=f'absolute RMSE difference ({UNITS[var]})')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
    axes.flat[0].legend(fontsize=7)
    axes.flat[-1].axis('off')
    fig.suptitle('SFNO B epoch 41, val_dTm2, N=23: two fresh single-precision processes, same GPU')
    fig.savefig(root / 'repeat_differences.png', dpi=140)
    fig.savefig(root / 'repeat_differences.pdf')
    plt.close(fig)
    print(f'[REPEAT] {len(rows)} channels; exact={all(r["abs_difference"] == 0 for r in rows)}', flush=True)


def parity_figure(root):
    import matplotlib.pyplot as plt
    reports = [json.loads((root / f'parity_step{s}.json').read_text()) for s in (1, 2, 3)]
    assert all(r['losses_identical'] and max(r['leaf_max_abs_differences']) == 0 for r in reports)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for r, color in zip(reports, evaluator.OKABE_ITO):
        axes[0].plot(r['leaf_max_abs_differences'], '.', color=color,
                     label=f'interrupt after update {r["stop_step"]}')
        axes[1].plot(np.arange(2), np.asarray(r['full_losses']) - r['resumed_losses'], 'o', color=color)
    axes[0].set(xlabel='model/optimizer/epoch leaf index', ylabel='max absolute difference (leaf units)')
    axes[1].set(xlabel='epoch', ylabel='train loss difference (dimensionless)')
    axes[0].legend(fontsize=7)
    fig.suptitle('Tiny SFNO reload parity, double precision: N=3 starts, 2 epochs, batch=2')
    fig.savefig(root / 'reload_parity.png', dpi=140)
    fig.savefig(root / 'reload_parity.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('dates', 'repeat', 'parity'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--base', type=Path, default=Path('/work/bb1596/b381103/duo_era5_pairs'))
    ap.add_argument('--round2', type=Path, default=Path('/scratch/b/b381103/duo_era5_pairs/handoff/round2'))
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.action == 'dates':
        date_manifest(args.root, args.base)
    elif args.action == 'repeat':
        repeat_audit(args.root, args.round2)
    else:
        parity_figure(args.root)


if __name__ == '__main__':
    main()
