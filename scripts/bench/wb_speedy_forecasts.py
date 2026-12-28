"""Matched untrained ERA5 forecasts; reuse WB cases, rollout and scorer APIs."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import time

FIELDS = ('t850', 'z500', 'u850', 'q700', 'ps')
LEADS = (6, 24, 120)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_cases(path):
    """Restore Field payloads through the public constructor, without mutation.

    The saved legacy pickle uses slot assignment, which Field intentionally
    refuses. Decode those slots into temporary plain records, then construct
    real immutable Fields with every metadata slot preserved.
    """
    import jax
    from legoesm.core.field import Field

    class FieldRecord:
        __slots__ = Field.__slots__

    class CaseUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ('legoesm.core.field', 'Field'):
                return FieldRecord
            return super().find_class(module, name)

    with Path(path).open('rb') as stream:
        raw = CaseUnpickler(stream).load()

    def restore(value):
        if isinstance(value, FieldRecord):
            return Field(**{key: getattr(value, key) for key in Field.__slots__})
        return value

    return jax.tree.map(restore, raw, is_leaf=lambda x: isinstance(x, FieldRecord))


def verify_cases(a):
    meta = json.loads((a.cases/'cases.json').read_text())
    assert sha(a.cases/'cases.pkl') == meta['cases_file_sha256']
    cases = load_cases(a.cases/'cases.pkl')
    assert len(cases) == meta['n'] == 8
    for case, expected in zip(cases, meta['case_sha256'], strict=True):
        assert tree_sha(case) == expected
    result = base_meta(a) | dict(status='complete', n=8,
        cases_file_sha256=meta['cases_file_sha256'], prep_probe_sha256=meta['probe_sha256'],
        all_case_payload_hashes_match=True)
    a.out.write_text(json.dumps(result, indent=2))
    print('WB_SPEEDY_CASE_CODEC_VERIFIED', json.dumps(result), flush=True)


def tree_sha(tree):
    import jax
    import numpy as np
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        data = np.asarray(leaf)
        if data.dtype == object:
            raise TypeError('object leaf cannot fingerprint a forecast')
        digest.update(jax.tree_util.keystr(path).encode())
        digest.update(str((data.shape, data.dtype)).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def frontend():
    spec = importlib.util.spec_from_file_location('forecast_wbtrain', 'scripts/run/train_weatherbench_scale.py')
    wb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wb)
    return wb


def config(wb, deck):
    return wb.build_scale_config_from_args(['--config', str(deck), '--mode', 'physics',
        '--training-core', 'spectral', '--column-devices', '2', '--adjoint-steps', '6'])


def base_meta(a):
    return dict(model_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        probe_sha256=sha(__file__), deck_sha256=sha(a.deck), job=os.environ.get('SLURM_JOB_ID'),
        date_utc=datetime.now(timezone.utc).isoformat())


def precision_record():
    from legoesm.core.precision import get_policy
    policy = get_policy()
    return {key: str(getattr(policy, key)) for key in
            ('storage', 'compute', 'accumulate', 'control', 'transcendentals')}


def sigma_record(sigma):
    import numpy as np
    return {key: dict(dtype=str(getattr(sigma, key).dtype), values=np.asarray(getattr(sigma, key)).tolist())
            for key in ('sigma_half', 'sigma_full', 'dsigma')}


def diagnose_snapshot(state, grid, sigma, diagnose):
    # The shared API returns both data/masks and target coordinates.
    fields, valid, lat, lon = diagnose(state, grid, sigma, resolution_deg=1.5,
                                        include_surface_pressure=True)
    import numpy as np
    assert all(np.asarray(fields[k]).shape == (len(lat), len(lon)) for k in FIELDS)
    return fields, valid


def prepare(a):
    import jax
    import numpy as np
    import yaml
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training import scale_build as sb
    from legoesm.training.era5_to_state import open_era5_zarr
    from evaluations.wb_era5_cases import build_forecast_cases
    yml = yaml.safe_load(a.deck.read_text())
    cfg = config(frontend(), a.deck)
    grid = create_gaussian_grid(int(yml['spectral']['n_max']))
    sigma = create_sigma_coordinate(int(yml['nlev']))
    expected = json.loads(a.sigma_record.read_text())['sigma_arrays']
    for name in ('sigma_half', 'sigma_full', 'dsigma'):
        np.testing.assert_array_equal(np.asarray(getattr(sigma, name)),
            np.asarray(expected[name]['values'], dtype=expected[name]['dtype']))
    era = sb.wb_era5_config(cfg, yml)
    ds = open_era5_zarr(era.zarr_store)
    times = np.asarray(ds.time.values, dtype='datetime64[ns]')
    dates = [np.datetime64('2020-01-01T00')+np.timedelta64(k*1092, 'h') for k in range(8)]
    start = int(np.searchsorted(times, dates[0]))
    for k, date in enumerate(dates):
        idx = start+k*1092//int(era.dt_hours)
        assert times[idx] == date
        for lead in LEADS:
            assert times[idx+lead//int(era.dt_hours)] == date+np.timedelta64(lead, 'h')
    cases = build_forecast_cases(era, grid, sigma, leads_hours=LEADS, eval_year=2020,
        n_inits=8, init_stride_hours=1092, resolution_deg=1.5, ds=ds,
        aerosol=sb.wb_aerosol_spec(yml), microphysics=sb.wb_ic_microphysics('physics', yml),
        microphysics_config=sb.wb_ic_microphysics_config('physics', yml),
        flux_climatology=sb.wb_flux_climatology(cfg, yml, grid),
        sea_ice_climatology=sb.wb_sea_ice_climatology(cfg, yml, grid), include_surface_pressure=True)
    assert len(cases) == 8
    for case in cases:
        for lead in LEADS:
            for field in FIELDS:
                value = np.asarray(case.verif_by_lead[lead]['fields'][field])
                valid = np.asarray(case.verif_by_lead[lead]['valid'][field])
                assert valid.any() and np.isfinite(value[valid]).all()
    cases = jax.tree.map(np.asarray, cases)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out/'cases.pkl'
    path.write_bytes(pickle.dumps(cases, protocol=5))
    meta = base_meta(a) | dict(status='complete', dates=[str(d) for d in dates],
        case_sha256=[tree_sha(c) for c in cases], cases_file_sha256=sha(path),
        sigma_record_sha256=sha(a.sigma_record), sigma_arrays=sigma_record(sigma),
        precision_policy=precision_record(), grid=[grid.n_lat, grid.n_lon, sigma.n_levels],
        dt=1800., leads=list(LEADS), fields=list(FIELDS), resolution_deg=1.5,
        era5_store=era.zarr_store, n=8)
    (a.out/'cases.json').write_text(json.dumps(meta, indent=2))
    print('WB_SPEEDY_FORECAST_CASES_COMPLETE', json.dumps(meta), flush=True)


def run(a):
    # Apply the same production backend defaults before any JAX initialization.
    backend = Path('packages/core/legoesm/runtime/backend.py')
    spec = importlib.util.spec_from_file_location('forecast_backend', backend)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    policy.set_xla_flags(policy.NVIDIA_GPU_XLA_FLAGS)
    import jax
    wb = frontend()
    wb._init_distributed(2)
    import equinox as eqx
    import jax.numpy as jnp
    import numpy as np
    import yaml
    from legoesm.atmosphere.dynamics.gcm.speedy_pe import SpeedyDycoreConfig
    from legoesm.training import scale_build as sb
    from legoesm.training.neural_gcm_spectral import spectral_state_to_carry
    from evaluations.wb_forecast import diagnose_and_regrid
    jax.config.update('jax_enable_compilation_cache', False)
    meta = json.loads((a.cases/'cases.json').read_text())
    assert sha(a.cases/'cases.pkl') == meta['cases_file_sha256']
    assert meta['model_sha'] == base_meta(a)['model_sha']
    assert meta['deck_sha256'] == sha(a.deck)
    cases = load_cases(a.cases/'cases.pkl')
    yml = yaml.safe_load(a.deck.read_text())
    yml['spectral'] = dict(yml['spectral'], dycore=a.dycore)
    if a.dycore == 'speedy':
        yml['spectral'].setdefault('speedy_time_filter', 0.06)
    mesh = wb._init_column_mesh(2)
    _, grid, sigma, params, make_seg, _, dt = sb.build_mode_components(config(wb, a.deck), yml, column_mesh=mesh)
    assert dt == meta['dt'] and [grid.n_lat, grid.n_lon, sigma.n_levels] == meta['grid']
    assert sigma_record(sigma) == meta['sigma_arrays']
    assert precision_record() == meta['precision_policy']
    make_seg(params)  # Existing table warmup, outside tracing.
    arr, static = eqx.partition(params, eqx.is_inexact_array)
    assert len(jax.tree.leaves(arr)) == 115
    place, place_rep, in_trace_rep = wb._column_placers(mesh, int(grid.n_lat), int(grid.n_lat*grid.n_lon))
    arr = jax.block_until_ready(place_rep(arr))
    parameter_sha = tree_sha(arr)
    report = base_meta(a) | dict(status='partial', dycore=a.dycore, protocol=meta,
        parameter_sha256=parameter_sha, trainable_arrays=115, devices=[str(d) for d in jax.devices()],
        hardware=[d.device_kind for d in jax.devices()], backend_policy_sha256=sha(backend),
        effective_xla_flags=os.environ.get('XLA_FLAGS', ''),
        pool=os.environ.get('XLA_CLIENT_MEM_FRACTION'),
        preallocate=os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'), records=[])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'forecast.json').write_text(json.dumps(report, indent=2))

    def forward(arr_, initial, forcing):
        seg = make_seg(in_trace_rep(eqx.combine(arr_, static)))
        st, ps, rad, offset = initial, None, None, 0
        snapshots, feasibility, memory_finite = [], [], []
        for lead in LEADS:
            end = int(lead*3600/dt)
            kw = dict(return_phys_state=True, return_rad_tendency=True)
            if offset:
                kw.update(step_offset=offset, phys_state_in=ps, rad_tendency_in=rad)
            st, ps, rad = seg._roll(st, end-offset, forcing, **kw)
            snapshots.append(st.curr if a.dycore == 'speedy' else st)
            if a.dycore == 'speedy':
                feasibility.append((st.tracer_sink_deficit, st.tracer_substeps_needed))
            floating = [x for x in jax.tree.leaves((st, ps, rad))
                        if hasattr(x, 'dtype') and jnp.issubdtype(x.dtype, jnp.inexact)]
            memory_finite.append(jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in floating])))
            offset = end
        return tuple(snapshots), tuple(feasibility), tuple(memory_finite)

    compiled = jax.jit(forward)
    for i, case in enumerate(cases):
        assert tree_sha(case) == meta['case_sha256'][i]
        initial, forcing = jax.block_until_ready(place((case.init_state, case.forcing)))
        before = tree_sha((arr, initial, forcing))
        started = time.perf_counter()
        rows = []
        try:
            states, feasibility, memory_finite = jax.block_until_ready(compiled(arr, initial, forcing))
            elapsed = time.perf_counter()-started
            after = tree_sha((arr, initial, forcing))
            for j, (lead, state) in enumerate(zip(LEADS, states, strict=True)):
                try:
                    row = dict(case=i, date=meta['dates'][i], lead=lead, wall_s=elapsed,
                               input_unchanged=before == after, status='FINITE')
                    finite = bool(memory_finite[j]) and all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(state))
                    if finite:
                        fields, valid = diagnose_snapshot(state, grid, sigma, diagnose_and_regrid)
                        finite = all(np.isfinite(np.asarray(fields[k])).all() for k in FIELDS)
                        if finite:
                            filename = f'case{i}_lead{lead}.npz'
                            np.savez_compressed(a.out/filename,
                                **{f'field_{k}': np.asarray(fields[k]) for k in FIELDS},
                                **{f'valid_{k}': np.asarray(valid[k]) for k in FIELDS})
                            row['fields_file'] = filename
                            row['fields_sha256'] = sha(a.out/filename)
                    if not finite:
                        row['status'] = 'BLOW_UP'
                    elif before != after:
                        row['status'] = 'INPUT_MUTATION'
                    if a.dycore == 'speedy':
                        deficit, needed = map(float, feasibility[j])
                        row.update(sink_deficit=deficit if np.isfinite(deficit) else None,
                                   substeps_needed=needed if np.isfinite(needed) else None,
                                   native_feasibility=bool(np.isfinite([deficit, needed]).all() and deficit == 0. and needed <= SpeedyDycoreConfig().tracer_substeps))
                    if finite:
                        carry = jax.device_get(spectral_state_to_carry(state, grid, sigma))
                        extremes = {key: [float(np.min(getattr(carry, key))), float(np.max(getattr(carry, key)))]
                                    for key in ('T', 'u', 'v', 'p_s', 'q_v')}
                        row['extrema'] = {key: [v if np.isfinite(v) else None for v in values]
                                          for key, values in extremes.items()}
                        if not all(np.isfinite(v) for values in extremes.values() for v in values):
                            row['status'] = 'BLOW_UP'
                    rows.append(row)
                except Exception as exc:
                    rows.append(dict(case=i, date=meta['dates'][i], lead=lead,
                        status='DIAGNOSTIC_FAILURE', error=f'{type(exc).__name__}: {exc}'))
        except Exception as exc:
            done = {r['lead'] for r in rows}
            rows.extend(dict(case=i, date=meta['dates'][i], lead=lead, status='EXECUTION_FAILURE',
                         error=f'{type(exc).__name__}: {exc}') for lead in LEADS if lead not in done)
        report['records'].extend(rows)
        (a.out/'forecast.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print('WB_SPEEDY_FORECAST_CASE', a.dycore, i, json.dumps(rows, allow_nan=False), flush=True)
    report['status'] = 'complete'
    (a.out/'forecast.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print('WB_SPEEDY_FORECAST_ARM_COMPLETE', a.dycore, flush=True)
    if any(r['status'] != 'FINITE' or r.get('native_feasibility') is False for r in report['records']):
        raise SystemExit(1)


def validate_pair(pe, sp):
    for key in ('model_sha', 'probe_sha256', 'deck_sha256', 'protocol', 'parameter_sha256',
                'trainable_arrays', 'devices', 'hardware', 'backend_policy_sha256', 'pool', 'preallocate',
                'effective_xla_flags'):
        if key not in pe or key not in sp or pe[key] != sp[key]:
            raise ValueError(f'forecast pair mismatch: {key}')
    if pe['status'] != sp['status'] or pe['status'] != 'complete':
        raise ValueError('incomplete forecast arm')
    if pe['dycore'] != 'spectral_pe' or sp['dycore'] != 'speedy':
        raise ValueError('distinct forecast arms required')
    protocol = pe['protocol']
    dates = protocol['dates']
    if (protocol['n'] != 8 or len(dates) != 8 or len(set(dates)) != 8
            or {(int(d[5:7])-1)//3 for d in dates} != {0, 1, 2, 3}
            or protocol['leads'] != list(LEADS) or protocol['fields'] != list(FIELDS)):
        raise ValueError('forecast requires eight unique seasonal dates and the registered fields/leads')
    expected = {(i, lead) for i in range(8) for lead in LEADS}
    for arm in (pe, sp):
        actual = [(r['case'], r['lead']) for r in arm['records']]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError('missing or duplicate forecast case/lead')
    return True


def merge(a):
    import numpy as np
    from evaluations.wb_era5_cases import climatology_from_cases
    from evaluations.wb_forecast import score_forecast
    from evaluations.wb_regrid import wb2_grid
    pe, sp = [json.loads((a.results/arm/'forecast.json').read_text()) for arm in ('spectral_pe', 'speedy')]
    validate_pair(pe, sp)
    cases = load_cases(a.cases/'cases.pkl')
    assert sha(a.cases/'cases.pkl') == pe['protocol']['cases_file_sha256']
    clim = climatology_from_cases(cases)  # Only RMSE/bias reported; no ACC claim.
    lat, _ = wb2_grid(1.5)
    rows = []
    for i, case in enumerate(cases):
        for lead in LEADS:
            entries = [next(r for r in arm['records'] if r['case'] == i and r['lead'] == lead)
                       for arm in (pe, sp)]
            loaded = []
            for arm, entry in zip(('spectral_pe', 'speedy'), entries, strict=True):
                if entry['status'] == 'FINITE':
                    path = a.results/arm/entry['fields_file']
                    assert sha(path) == entry['fields_sha256']
                    loaded.append(dict(np.load(path)))
                else:
                    loaded.append(None)
            common = {}
            for field in FIELDS:
                mask = np.asarray(case.verif_by_lead[lead]['valid'][field]).copy()
                for data in loaded:
                    if data is not None:
                        mask &= data[f'valid_{field}']
                common[field] = mask
            for arm, entry, data in zip(('spectral_pe', 'speedy'), entries, loaded, strict=True):
                row = dict(entry, dycore=arm, scores=None, common_support_with_other=all(x is not None for x in loaded))
                if data is not None:
                    pred = {k: data[f'field_{k}'] for k in FIELDS}
                    verif = {k: case.verif_by_lead[lead]['fields'][k] for k in FIELDS}
                    score = score_forecast(pred, verif, {k: clim[k] for k in FIELDS}, lat, valid=common)
                    row['scores'] = {k: ({m: float(score[k][m]) for m in ('rmse', 'bias')}
                        if common[k].any() and all(np.isfinite(score[k][m]) for m in ('rmse', 'bias'))
                        else None) for k in FIELDS}
                    row['field_status'] = {k: ('FINITE' if row['scores'][k] is not None
                        else 'NO_VALID_CELLS_OR_NONFINITE_SCORE') for k in FIELDS}
                    if not any(row['scores'][k] is not None for k in FIELDS):
                        row['status'] = 'NO_VALID_CELLS'
                    weights = np.cos(np.deg2rad(lat))[:, None]*np.ones_like(common['ps'])
                    row['scorable_area_fraction'] = {k: float(np.sum(weights*mask)/np.sum(weights)) for k, mask in common.items()}
                rows.append(row)
    aggregate = {}
    for arm in ('spectral_pe', 'speedy'):
        aggregate[arm] = {}
        for lead in LEADS:
            selected = [r for r in rows if r['dycore'] == arm and r['lead'] == lead]
            valid = [r for r in selected if r['scores'] is not None
                     and all(r['scores'][k] is not None for k in FIELDS)]
            by_field = {}
            for field in FIELDS:
                finite = [r for r in selected if r['scores'] is not None and r['scores'][field] is not None]
                by_field[field] = dict(n_finite=len(finite), n_total=8,
                    mean_rmse=(float(np.mean([r['scores'][field]['rmse'] for r in finite]))
                               if len(finite) == 8 else None))
            aggregate[arm][lead] = dict(n_finite=len(valid), n_total=8, by_field=by_field,
                all_common_support=all(r['common_support_with_other'] for r in selected),
                # Never present a mean of survivors as the eight-date result.
                mean_rmse=({k: float(np.mean([r['scores'][k]['rmse'] for r in valid])) for k in FIELDS}
                           if len(valid) == 8 else None))
    result = dict(protocol=pe['protocol'], parameter_sha256=pe['parameter_sha256'],
        arms={'spectral_pe': pe, 'speedy': sp}, records=rows, aggregate=aggregate,
        score_protocol='WB1.5deg cosine-area RMSE; mean of eight per-date RMSEs; common valid cells when both arms finite; failures retained',
        date_utc=datetime.now(timezone.utc).isoformat(), probe_sha256=sha(__file__))
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print('WB_SPEEDY_FORECAST_PAIR_COMPLETE', json.dumps(aggregate), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('prepare', 'verify', 'run', 'merge'), required=True)
    p.add_argument('--deck', type=Path, default=Path('config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml'))
    p.add_argument('--sigma-record', type=Path)
    p.add_argument('--cases', type=Path)
    p.add_argument('--results', type=Path)
    p.add_argument('--dycore', choices=('spectral_pe', 'speedy'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    {'prepare': prepare, 'verify': verify_cases, 'run': run, 'merge': merge}[a.mode](a)


if __name__ == '__main__':
    main()
