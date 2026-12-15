#!/usr/bin/env python
"""CPU-only SFNO generation launch gates; never launches a dycore campaign.

Native full-state integrals reuse the 3-hour probe. An operator increment
is not a physical torque estimate: missing terms keep the pilot blocked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from scripts.validate.sfno_round2_controls import digest, write_json
from scripts.validate.sfno_round3_controls import validate_dates, write_csv
from scripts.data import prep_levante_era5_ic as prep


def shifted_clearance(rows):
    """Independent all-heldout check of every shifted parent's 3 h window."""
    validate_dates(rows)
    held = sorted({np.datetime64(r['start'], 'h') for r in rows if r['split'] != 'train'})
    if not held:
        raise ValueError('no held-out starts to audit')
    parents = {r['start'] for r in rows if r['split'] == 'train' and r['shift_k'] == 0}
    result = []
    for r in rows:
        if r['split'] != 'train' or not r['shift_k']:
            continue
        if r['start'] not in parents:
            raise ValueError('shift lacks exact base parent')
        t = np.datetime64(r['start'], 'h')
        distances = np.abs((np.asarray(held) - t).astype('timedelta64[h]').astype(int))
        i = int(np.argmin(distances))
        gap = int(distances[i])
        if gap < 263 or gap - 3 < 260:
            raise ValueError('shifted-parent cross-split clearance')
        result.append(dict(shift_k=r['shift_k'], start=r['start'],
                           nearest_heldout=str(held[i]), start_gap_h=gap,
                           window_clearance_h=gap - 3))
    if not result:
        raise ValueError('no shifted parents')
    return result


def precision_receipt(dyn, bundle):
    """Check actual floating state/grid leaves as well as policy, before advance."""
    import jax
    from legoesm.core.precision import get_policy
    def floats(tree):
        return sorted({str(np.asarray(x).dtype) for x in jax.tree_util.tree_leaves(tree)
                       if hasattr(x, 'dtype') and np.issubdtype(x.dtype, np.floating)})
    policy = get_policy()
    roles = {k: str(np.dtype(getattr(policy, k))) for k in ('storage', 'compute', 'accumulate', 'control')}
    state, grid = floats(bundle), floats(dyn.grid.ctx_np)
    if not jax.config.x64_enabled or set(roles.values()) != {'float64'} or state != ['float64'] or grid != ['float64']:
        raise ValueError(f'native fp64 gate: policy={roles} state={state} grid={grid}')
    if dyn.config.storage_dtype != 'float64':
        raise ValueError('native storage config is not fp64')
    def leaf_types(tree):
        return {jax.tree_util.keystr(path): dict(shape=list(x.shape), dtype=str(x.dtype))
                for path, x in jax.tree_util.tree_flatten_with_path(tree)[0]
                if hasattr(x, 'dtype')}
    return dict(policy=roles, state_dtypes=state, grid_dtypes=grid,
                state_leaves=leaf_types(bundle), grid_leaves=leaf_types(dyn.grid.ctx_np),
                storage_dtype=dyn.config.storage_dtype, jax_enable_x64=True,
                config=dyn.config._asdict())


def heat_closure(requested_j, returned_j, withheld_j, *, withheld_abs_j=None):
    """Positive requested heat enters gas; withheld heat remains an explicit debt."""
    withheld_abs_j = abs(withheld_j) if withheld_abs_j is None else withheld_abs_j
    vals = np.array([requested_j, returned_j, withheld_j, withheld_abs_j], dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError('nonfinite heat budget')
    if withheld_abs_j < abs(withheld_j):
        raise ValueError('withheld magnitude is smaller than its net')
    residual = float(requested_j - returned_j - withheld_j)
    relative = abs(residual) / max(abs(requested_j), abs(returned_j), 1.0)
    return dict(requested_j=requested_j, returned_j=returned_j, withheld_j=withheld_j,
                withheld_abs_j=withheld_abs_j,
                residual_j=residual, relative_residual=relative,
                application_closed=relative <= 1e-10,
                # Passing accounting with nonzero withheld heat is not conservation.
                withheld_debt=withheld_abs_j != 0.0)


def native_step_budget(dyn, bundle, view, before, after, step, dt):
    from scripts.data.generate_fv3_duo_era5_pairs import probe
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    pre = probe.budgets(dyn, probe.pre_remap_bundle(dyn, bundle), view)
    keys = ('dry_mass', 'vapour_mass', 'energy', 'lid_pv', 'aam')
    start = {k: before[k] for k in keys}
    end = {k: after[k] for k in keys}
    delta = {k: end[k] - start[k] for k in keys}
    fractional = {k: delta[k] / start[k] if start[k] else None for k in keys}
    ci = slice(dyn.grid.ng, dyn.grid.ng + dyn.grid.n)
    area = np.stack([np.asarray(g['area'])[ci, ci] for g in dyn.grid.ctx_np['gs6']])
    columns = dyn.last_pre_remap.get('heat_budget')
    heat = None if columns is None else heat_closure(*(
        float(np.sum(np.asarray(columns, dtype=np.float64)[..., k] * area, dtype=np.float64) / FV3_GRAV)
        for k in range(3)), withheld_abs_j=float(np.sum(
            np.asarray(dyn.last_pre_remap['heat_limiter_removed'], dtype=np.float64)[..., 1] * area,
            dtype=np.float64) / FV3_GRAV))
    return dict(step=step, time_s=step * dt, start=start, end=end,
                signed_change=delta, fractional_change=fractional,
                mass_at_bar={k: fractional[k] is not None and abs(fractional[k]) <= 1e-10
                             for k in ('dry_mass', 'vapour_mass')},
                energy_plus_lid_change_j=delta['energy'] + delta['lid_pv'], heat=heat,
                # pre-remap q is post-step q; never use its mass as a stage budget.
                remap_aam_increment=after['aam'] - pre['aam'],
                acoustic_transport_aam_increment=pre['aam'] - before['aam'],
                mountain_pressure_torque=None, damping_torque=None,
                physical_aam_residual=None,
                torque_verdict='UNMEASURED: operator increments do not attribute physical torque',
                upstream_ke_removal_j=None,
                conservation_pass=False)


def storage_bytes(path):
    """Logical and allocated regular-file bytes, excluding symlink targets."""
    if Path(path).is_symlink():
        raise ValueError(f'storage inventory refuses symlink: {path}')
    total, allocated, files = 0, 0, 0
    pending = [Path(path)]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError(f'storage inventory refuses symlink: {entry.path}')
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    s = entry.stat(follow_symlinks=False)
                    total += s.st_size
                    allocated += s.st_blocks * 512
                    files += 1
    return dict(logical_bytes=total, allocated_bytes=allocated, files=files)


def invariant_receipt(path):
    resolved = path.resolve(strict=True)
    s = resolved.stat()
    if not s.st_size:
        raise ValueError('empty invariant source')
    before = digest(resolved)
    result = subprocess.run([prep.CDO, '-s', 'showcode', str(path)],
                            capture_output=True, text=True, timeout=120)
    if result.returncode or result.stdout.split() != ['129']:
        raise ValueError(f'invariant parameter check failed: {result}')
    # fldmean forces a data read, not only a GRIB-header inventory.
    data = subprocess.run([prep.CDO, '-s', 'output', '-fldmean', str(path)],
                          capture_output=True, text=True, timeout=120)
    values = np.asarray([float(x) for x in data.stdout.split()])
    if data.returncode or not values.size or not np.isfinite(values).all():
        raise ValueError(f'invariant field read failed: {data.stderr}')
    after = digest(resolved)
    if before != after or path.resolve(strict=True) != resolved:
        raise ValueError('invariant changed during audit')
    return dict(path=str(path), link_target=os.readlink(path) if path.is_symlink() else None,
                resolved=str(resolved), bytes=s.st_size, sha256=before,
                cdo_codes=result.stdout, cdo_read=data.stdout,
                status='CONFIRMED readable parameter129; no replacement fetched')


def pilot_rows(rows):
    """Round-3 spec: earliest seasonal/year-quartile/hour-quartile combinations."""
    base = sorted((r for r in rows if r['split'] == 'train' and r['shift_k'] == 0), key=lambda r: r['start'])
    years = sorted({int(r['start'][:4]) for r in base})
    quartiles = {int(y): q for q, group in enumerate(np.array_split(years, 4)) for y in group}
    chosen = []
    for season in range(4):
        for quartile in range(4):
            eligible = [r for r in base if (int(r['start'][5:7]) % 12) // 3 == season
                        and quartiles[int(r['start'][:4])] == quartile
                        and int(r['start'][11:13]) // 6 == quartile]
            if not eligible:
                raise ValueError('pilot seasonal/year/hour slot unavailable')
            chosen.append(dict(eligible[0]))
    chosen.sort(key=lambda r: r['start'])
    seasonal = set()
    shifted = []
    for r in chosen:
        season = (int(r['start'][5:7]) % 12) // 3
        if season not in seasonal:
            seasonal.add(season)
            shifted.append({**r, 'shift_k': (-4, -2, 2, 4)[len(shifted)]})
    result = chosen + shifted
    validate_dates(result)
    return result


def audit(root, manifest, base):
    root.mkdir(exist_ok=True, parents=True)
    main = json.loads((root / 'live_main.json').read_text())['sha']
    remote = (root / 'ls_remote_main.txt').read_text().split()[0]
    if main != remote:
        raise ValueError('live main moved between API and git receipts; refresh both')
    source_paths = (
        'packages/atmosphere/legoesm/atmosphere/dynamics/gcm/fv3_duo_dynamics.py',
        'packages/core/legoesm/core/conservation.py',
        'packages/tools/legoesm/diagnostics/angular_momentum.py',
        'packages/core/legoesm/core/fv3_mapz.py',
    )
    sources = {}
    for path in source_paths:
        text = subprocess.check_output(['git', 'show', f'{main}:{path}'], text=True)
        filename = 'live_main_' + Path(path).name
        (root / filename).write_text(text)
        sources[path] = dict(sha256=digest(root / filename), receipt=filename,
                            candidate_sha256=digest(Path(path)))
    for number in (2760, 2815):
        result = subprocess.run(['gh', 'api', f'repos/climate-federation/legoESM/pulls/{number}'],
                                capture_output=True, text=True, timeout=120)
        (root / f'pr_{number}.json').write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(result.stderr)
        files = subprocess.check_output(['gh', 'api', '--paginate',
            f'repos/climate-federation/legoESM/pulls/{number}/files'], text=True)
        (root / f'pr_{number}_files.json').write_text(files)
    write_json(root / 'live_precision_audit.json', dict(main_sha=main, source_files=sources,
        utc=datetime.now(timezone.utc).isoformat(),
        interpretation='Source/default evidence only. No fp32 native runtime certification or fix backport; generation is explicitly fp64.'))
    rows = json.loads(manifest.read_text())['rows']
    clearance = shifted_clearance(rows)
    write_csv(root / 'shifted_clearance.csv', clearance)
    selection = pilot_rows(rows)
    write_json(root / 'pilot_dates.json', dict(rows=selection, parent_manifest_sha256=digest(manifest)))
    write_csv(root / 'pilot_dates.csv', [{k: r[k] for k in ('split', 'shift_k', 'start')} for r in selection])
    inv = invariant_receipt(prep._grib_path(129, 1940, 1, kind='inv'))
    write_json(root / 'invariant.json', inv)
    # Check every pilot source's actual hourly/level inventory using CDO.
    source_rows = []
    for r in selection[:16]:
        t = r['start']
        y, m, d = map(int, t[:10].split('-'))
        hour = int(t[11:13])
        for kind, codes in (('pl', (129, 130, 131, 132, 133)), ('sf', (134, 235))):
            for code in codes:
                p = prep._grib_path(code, y, m, kind=kind, day=d)
                stamp = subprocess.run([prep.CDO, '-s', 'showtimestamp', str(p)], capture_output=True, text=True, timeout=120)
                levels = subprocess.run([prep.CDO, '-s', 'showlevel', str(p)], capture_output=True, text=True, timeout=120)
                got = stamp.stdout.split()
                expected = t + ':00:00'
                valid = stamp.returncode == levels.returncode == 0 and got.count(expected) == 1
                lev = [float(v) for v in levels.stdout.split()]
                valid &= bool(lev) and (len(lev) == 37 if kind == 'pl' else True)
                source_rows.append(dict(start=t, code=code, kind=kind, path=str(p), bytes=p.stat().st_size,
                                        hour=hour, requested_timestamp=expected, timestamps=got,
                                        levels=lev, confirmed=bool(valid), error=stamp.stderr + levels.stderr))
        print(f'[SOURCE] {t}: metadata inventoried', flush=True)
    write_json(root / 'pilot_source_coverage.json', source_rows)
    # Actual existing prep path, at the chronological extremes of the arbitrary
    # pilot schedule. This builds ERA5 ICs on CPU, never advances a dycore.
    ingestion = []
    from legoesm.training.era5_to_state import open_era5_zarr
    for r in (selection[0], selection[15]):
        t = r['start']
        y, m, d = map(int, t[:10].split('-'))
        target = root / f'era5_ingestion_{t}.zarr'
        if target.exists():
            raise FileExistsError(f'never overwrite an existing ingestion receipt: {target}')
        src = prep.build_era5_ic_zarr(y, m, d, target, hour=int(t[11:13]),
                                      grid='gaussian', with_geopotential=True)
        ds = open_era5_zarr(str(src))
        actual = np.atleast_1d(ds.time.values).astype('datetime64[h]')
        if actual.tolist() != [np.datetime64(t, 'h')]:
            raise ValueError('arbitrary-date ingestion substituted a timestamp')
        if (ds.sizes['lat'], ds.sizes['lon'], ds.sizes['level']) != (640, 1280, 37):
            raise ValueError('arbitrary-date ingestion shape mismatch')
        ingestion.append(dict(start=t, path=str(src), sizes=dict(ds.sizes),
                              variables=list(ds.data_vars), time=str(actual[0]),
                              metadata_sha256=digest(src / 'zarr.json')))
        ds.close()
        print(f'[INGESTION] {t}: exact time and N320/37 levels', flush=True)
    write_json(root / 'ingestion.json', ingestion)
    storage_audit(root, manifest, base)


def storage_audit(root, manifest, base):
    """Resume only the byte census; retain already completed source receipts."""
    from concurrent.futures import ThreadPoolExecutor
    rows = json.loads(manifest.read_text())['rows']
    clearance = shifted_clearance(rows)
    selection = json.loads((root / 'pilot_dates.json').read_text())['rows']
    source_rows = json.loads((root / 'pilot_source_coverage.json').read_text())
    inv = json.loads((root / 'invariant.json').read_text())
    records = []
    groups = {'c192_l64_3h_heat_exact' + suffix for suffix in ('', '_dTm4', '_dTm2', '_dTp2', '_dTp4')}
    for raw in sorted(base.glob('c192_l64_3h_heat_exact*')):
        if raw.name not in groups or not raw.is_dir():
            continue
        remapped = raw.with_name(raw.name + '_gauss384')
        if not remapped.is_dir():
            continue
        stores = [p for p in sorted(raw.glob('*.zarr')) if (remapped / p.name).is_dir()]
        from scripts.validate.sfno_round3_controls import split_of
        stores = [p for p in stores if split_of(p.name.removesuffix('.zarr')) == 'train']
        if len(stores) < 4:
            raise ValueError(f'insufficient matched training stores: {raw}')
        stores = [stores[int(i)] for i in np.linspace(0, len(stores) - 1, 4, dtype=int)]
        def measure(store):
            partner = remapped / store.name
            a, b = storage_bytes(store), storage_bytes(partner)
            return dict(raw=str(store), remapped=str(partner),
                        **{f'raw_{k}': v for k, v in a.items()},
                        **{f'remapped_{k}': v for k, v in b.items()})
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, record in enumerate(pool.map(measure, stores), 1):
                records.append(record)
                if i % 25 == 0:
                    print(f'[STORAGE] {raw.name}: {i}/{len(stores)}', flush=True)
        print(f'[STORAGE] {raw.name}: {len(records)} cumulative matched samples', flush=True)
    if not records:
        raise ValueError('no matched existing samples')
    if len(records) != 20:
        raise ValueError('storage sample must contain exactly four pairs in each of five groups')
    write_csv(root / 'storage_samples.csv', records)
    overhead = {str(p): p.stat().st_size for p in base.glob('c192_l64_3h_heat_exact*/grid_static.npz')}
    temp = {str(p): storage_bytes(p) for p in base.glob('c192_l64_3h_heat_exact*/tmp*') if p.is_dir()}
    free = shutil.disk_usage(base)
    max_pair = max(r['raw_logical_bytes'] + r['remapped_logical_bytes'] for r in records)
    max_alloc = max(r['raw_allocated_bytes'] + r['remapped_allocated_bytes'] for r in records)
    largest_temp = max([v['allocated_bytes'] for v in temp.values()] or [0])
    estimate = 10200 * max(max_pair, max_alloc) + largest_temp + sum(overhead.values())
    write_json(root / 'storage_summary.json', dict(n_pairs=len(records), max_pair_logical_bytes=max_pair,
        max_pair_allocated_bytes=max_alloc, existing_temp=temp, static_bytes=overhead,
        filesystem_total_bytes=free.total, filesystem_free_bytes=free.free,
        projection_bytes=estimate, below_80percent_free=estimate <= .8 * free.free,
        sampling='20 existing training pairs: four chronological index quartiles per shift group',
        verdict='PROVISIONAL sampled existing stores; full archive maximum and future pilot peak temp/compression unmeasured'))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  manifest_sha256=digest(manifest), invariant_sha256=inv['sha256'],
                  shifted_parent_count=len(clearance), pilot_outputs=len(selection),
                  source_inventory_pass=all(r['confirmed'] for r in source_rows),
                  source_metadata_only=True, conservation_launch_gate='BLOCKED: physical torques/upstream KE removal unmeasured')
    write_json(root / 'audit.json', report)
    print('[COMPLETE] CPU source, split, storage audit; launch remains blocked', flush=True)


def figures(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv
    from scripts.bench.bench_fv3_duo_era5_nh_3h import OKABE_ITO
    with (root / 'shifted_clearance.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, shift in enumerate((-4, -2, 2, 4)):
        values = sorted(int(r['window_clearance_h']) for r in rows if int(r['shift_k']) == shift)
        ax.plot(np.arange(1, len(values) + 1), values, color=OKABE_ITO[i + 1], label=f'{shift:+d} K, N={len(values)}')
    ax.axhline(260, color='black', linestyle='--', label='registered minimum 260 h')
    ax.set(xlabel='Parent rank within shift', ylabel='Nearest held-out 3 h window clearance (h)',
           title=f'Round 4 final dates: {len(rows)} shifted training parents\nAll held-out starts checked; spacing does not prove independence')
    ax.legend()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(root / f'shifted_clearance.{ext}')
    plt.close(fig)
    with (root / 'storage_samples.csv').open() as f:
        records = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, color, label in (('raw_logical_bytes', OKABE_ITO[5], 'Native raw'),
                               ('remapped_logical_bytes', OKABE_ITO[6], 'Gaussian remapped')):
        vals = sorted(int(r[key]) / 2**20 for r in records)
        ax.plot(np.arange(1, len(vals) + 1), vals, color=color, label=label)
    ax.set(xlabel='Sample rank (each series independently sorted)', ylabel='Logical store size (MiB/sample)',
           title=f'Round 4 existing C192 L64 / Gaussian 384x768: N={len(records)} matched pairs\nMeasured files, no new generation; future compression/temp remain unmeasured')
    ax.legend()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(root / f'storage_bytes.{ext}')
    plt.close(fig)
    if (root / 'native_control.json').exists():
        control = json.loads((root / 'native_control.json').read_text())
        fig, ax = plt.subplots(figsize=(9, 5))
        import re
        failed_log = root.parent / 'round4_tests-29755797.out'
        weak, = re.findall(r"'relative_residual': ([0-9.e+-]+)", failed_log.read_text())
        vals = [float(weak), control['heat']['relative_residual'], control['disabled_return']['relative_residual']]
        ax.bar(['20 m/s: rejected', '80 m/s: enabled', '80 m/s: disabled return'], vals,
               color=[OKABE_ITO[1], OKABE_ITO[3], OKABE_ITO[6]])
        ax.set_yscale('symlog', linthresh=1e-13)
        ax.axhline(1e-10, color='black', linestyle='--', label='application closure bar 1e-10')
        ax.set(ylabel='|requested − returned − withheld| / max(|heat|, 1 J)',
               title='Round 4 native C12 L5 CPU controls: N=1 step per case\nHeat application only; upstream KE and physical torques UNMEASURED')
        ax.legend()
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(root / f'native_heat_control.{ext}')
        plt.close(fig)
        native = control['native_step']
        units = dict(dry_mass='kg', vapour_mass='kg', energy='J', lid_pv='J', aam='kg m2/s')
        write_csv(root / 'native_endpoint.csv', [dict(quantity=k, units=units[k],
            start=native['start'][k], end=native['end'][k],
            signed_change=v, fractional_change=native['fractional_change'][k])
            for k, v in native['signed_change'].items()])
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].bar(['Dry', 'Vapour'], [native['signed_change'][k] for k in ('dry_mass', 'vapour_mass')], color=OKABE_ITO[5])
        axes[0].set(ylabel='Signed native mass change (kg)')
        axes[1].bar(['Energy', 'Lid pV', 'Sum'], [native['signed_change']['energy'], native['signed_change']['lid_pv'],
            native['energy_plus_lid_change_j']], color=OKABE_ITO[6])
        axes[1].set(ylabel='Signed native energy change (J)')
        axes[2].bar(['Acoustic + transport', 'Remap'], [native['acoustic_transport_aam_increment'],
            native['remap_aam_increment']], color=OKABE_ITO[3])
        axes[2].set(ylabel='Signed AAM operator increment (kg m²/s)')
        for ax in axes:
            ax.axhline(0, color='black', linewidth=.5)
            ax.tick_params(axis='x', labelrotation=15)
        fig.suptitle('Round 4 native C12 L5 CPU, 80 m/s initial wind: N=1 step (600 s)\nRaw changes; physical torque sources and upstream KE accounting UNMEASURED; no conservation pass')
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(root / f'native_budgets.{ext}')
        plt.close(fig)
    print('[COMPLETE] round-4 figures', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('audit', 'storage', 'figures'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--base', type=Path)
    args = ap.parse_args()
    if args.action == 'audit':
        audit(args.root, args.manifest, args.base)
    elif args.action == 'storage':
        storage_audit(args.root, args.manifest, args.base)
    else:
        figures(args.root)


if __name__ == '__main__':
    main()
