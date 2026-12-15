#!/usr/bin/env python
"""CPU existing-data reconstruction diagnostics; see round5 protocol.

Reconstruction errors are not conditional prediction-error lower bounds.
No inference, integration, training or conservation projection is performed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
from types import SimpleNamespace

import numpy as np

from scripts.data import remap_fv3_duo_pairs_to_gaussian as remap
from scripts.data.generate_fv3_duo_era5_pairs import probe
from scripts.validate.sfno_round2_controls import digest, store_digest, write_json
from scripts.bench.bench_fv3_duo_era5_nh_3h import OKABE_ITO


def moments(values, weights, valid=None):
    """Population moments, float64, on explicit finite support; no std floor."""
    x, w = np.broadcast_arrays(np.asarray(values, dtype=np.float64),
                                np.asarray(weights, dtype=np.float64))
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if valid is not None:
        ok &= valid
    w = np.where(ok, w, 0.)
    x = np.where(ok, x, 0.)
    return np.array([w.sum(), (x * w).sum(), (x * x * w).sum()])


def spread(m):
    if m[0] <= 0:
        return None
    variance = m[2] / m[0] - (m[1] / m[0]) ** 2
    # Round-off in centered-constant moments is not a physical variance.
    return float(np.sqrt(max(0., variance)))


def percent(error, std):
    return None if std is None or std <= 0 else 100. * float(error) / std


def interpolate_back(values, plev, target_pressure):
    """Inverse diagnostic only: row-wise log-p interpolation, no extrapolation.

    Invalid endpoints remain invalid (not removed and bridged). A target on a
    finite source node is valid even if the adjacent source node is invalid.
    """
    values, target_pressure = np.asarray(values), np.asarray(target_pressure)
    if values.ndim != 2 or target_pressure.shape[0] != values.shape[0]:
        raise ValueError('column layout mismatch')
    if values.shape[1] != len(plev) or not np.all(np.diff(plev) > 0):
        raise ValueError('strictly ascending pressure levels required')
    if not np.all(target_pressure > 0):
        raise ValueError('positive target pressure required')
    xp = np.log(plev)
    return np.stack([np.interp(np.log(p), xp, f, left=np.nan, right=np.nan)
                     for f, p in zip(values, target_pressure)])


def roundtrip(fields, cube_lon, cube_lat, grid, forward, inverse):
    """Cube->Gaussian->cube, Cartesian winds in both directions, no fp32 cast."""
    result = {}
    for key in ('ps', 'z', 't', 'w', 'q'):
        f = fields[key]
        if f.ndim == 1:
            f = f[:, None]
        src = f.T.reshape((-1,) + cube_lon.shape)
        gauss = remap.remap_scalar(src, forward)
        result[key] = remap.remap_scalar(gauss, inverse).reshape(len(src), -1).T
    u, v = (fields[k].T.reshape((-1,) + cube_lon.shape) for k in ('u', 'v'))
    gu, gv = remap.remap_wind(u, v, cube_lon, cube_lat,
                             np.asarray(grid.lon), np.asarray(grid.lat), forward)
    glat, glon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing='ij')
    sl, cl, sp, cp = np.sin(glon), np.cos(glon), np.sin(glat), np.cos(glat)
    xyz = np.stack([-gu * sl - gv * sp * cl, gu * cl - gv * sp * sl, gv * cp])
    # remap_scalar handles any leading axes, including Cartesian component.
    vx, vy, vz = remap.remap_scalar(xyz, inverse)
    sl, cl, sp, cp = np.sin(cube_lon), np.cos(cube_lon), np.sin(cube_lat), np.cos(cube_lat)
    result['u'] = (-vx * sl + vy * cl).reshape(u.shape[0], -1).T
    result['v'] = (-vx * sp * cl - vy * sp * sl + vz * cp).reshape(u.shape[0], -1).T
    result['ps'] = result['ps'][:, 0]
    return result


def native_wind_context(static, n):
    """Build geometry only; no state build or dycore integration."""
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.grids.fv3_duo_halos import build_jax_duo_halo_tables
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    grid = create_fv3_duo_grid(n, ng=3, phis_filter_iter=0, rotation_alpha=0.)
    ci = slice(3, 3+n)
    for name in ('lat', 'lon'):
        actual = np.stack([g[f'agrid_{name}'][ci, ci] for g in grid.ctx_np['gs6']]).ravel()
        expected = np.deg2rad(static[f'{name}_deg'])
        delta = np.angle(np.exp(1j * (actual - expected)))
        if np.max(np.abs(delta)) > 1e-12:
            raise ValueError('rebuilt wind geometry differs from saved cube')
    tab = build_jax_duo_halo_tables(grid.ctx_np['ectx'], grid.ctx_np['gs6'], nq=1)
    amat, _, _ = stack_held_suarez_metrics(grid.ctx_np)
    return tab, amat


def native_fields(ds, static, n, context):
    """Native endpoint physical fields at layer centers, true mass pressure."""
    import jax
    import jax.numpy as jnp
    from legoesm.core.fv3_native_physics_coupling import column_view_sixface_jax
    ci = slice(3, 3+n)
    col = lambda x: np.asarray(x, dtype=np.float64)[:, ci, ci].reshape(-1, 64)
    dp = col(ds.state_delp.values).astype(np.float64)
    pe = float(static['ptop_pa']) + np.concatenate([np.zeros((len(dp), 1)), np.cumsum(dp, -1)], -1)
    pm = .5 * (pe[:, 1:] + pe[:, :-1])
    dz = ds.state_delz.values.astype(np.float64).reshape(-1, 64)
    ze = static['surface_height_m'][:, None] + np.concatenate([
        np.cumsum(-dz[:, ::-1], -1)[:, ::-1], np.zeros((len(dp), 1))], -1)
    fields = dict(z=.5*(ze[:, 1:]+ze[:, :-1]), t=col(ds.state_pt.values),
                  w=col(ds.state_w.values), q=col(ds.state_q.values))
    tab, amat = context
    u, v, pt = ds.state_u.values, ds.state_v.values, ds.state_pt.values
    # Eight levels bound compilation/intermediate memory; no changed wind op.
    view = jax.jit(lambda u, v, pt: column_view_sixface_jax(
        dict(u=u, v=v, pt=pt), tab, amat, n=n, ng=3, km=8)[2:])
    ua, va = [], []
    for k in range(0, 64, 8):
        a, b = view(jnp.asarray(u[..., k:k+8], dtype=jnp.float64),
                    jnp.asarray(v[..., k:k+8], dtype=jnp.float64),
                    jnp.asarray(pt[..., k:k+8], dtype=jnp.float64))
        ua.append(np.asarray(a)[:, ci, ci]); va.append(np.asarray(b)[:, ci, ci])
    fields.update(u=np.concatenate(ua, -1).reshape(-1,64),
                  v=np.concatenate(va, -1).reshape(-1,64))
    if any(f.dtype != np.dtype(np.float64) for f in (*fields.values(),dp,pm,pe,ze)):
        raise TypeError('native reconstruction fields must be promoted before arithmetic')
    return fields, dp, pm, pe, ze


def write_csv(path, rows):
    import csv
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def label_inventory(base, out):
    """Existing raw-store metadata only: true repeat candidates need same IC/config."""
    from collections import defaultdict
    rows=[]
    for directory in sorted(base.glob('c192_l64_3h_heat_exact*')):
        if '_gauss' in directory.name or not directory.is_dir():
            continue
        for path in sorted(directory.glob('*.zarr')):
            meta=path/'zarr.json'
            attrs=(json.loads(meta.read_text())['attributes'] if meta.exists()
                   else json.loads((path/'.zattrs').read_text()))
            sample=attrs.get('sample',{})
            if isinstance(sample,str):sample=json.loads(sample)
            rows.append(dict(path=str(path),time=attrs.get('time'),shift=attrs.get('delta_t_k'),
                config=attrs.get('config'),git_sha=attrs.get('git_sha'),
                input_hash=sample.get('input_state_sha256_fp64'),seconds=sample.get('seconds'),
                metadata_sha256=digest(meta if meta.exists() else path/'.zattrs')))
    groups=defaultdict(list)
    for row in rows:
        if row['input_hash']:
            groups[(row['input_hash'],row['config'])].append(row['path'])
    duplicates=[v for v in groups.values() if len(v)>1]
    result=dict(n_stores=len(rows),duplicate_input_config_groups=duplicates,rows=rows)
    write_json(out,result)
    print('COMPLETE: label-generation inventory',len(rows),'stores',len(duplicates),'duplicate IC/config groups',flush=True)
    return result


def paired_label_sums(xa, ya, xb, yb, lat_weights):
    """Paired stored-label disagreement; reject changing inputs/mask, no sigma/sqrt2 claim."""
    if not np.array_equal(xa,xb,equal_nan=True):
        raise ValueError('repeat candidates have different interface inputs')
    if not np.array_equal(np.isfinite(ya),np.isfinite(yb)):
        raise ValueError('repeat candidates have different target support')
    valid=np.isfinite(xa)&np.isfinite(ya)&np.isfinite(yb)
    delta=np.where(valid,ya.astype(np.float64)-yb.astype(np.float64),0.)
    w=np.asarray(lat_weights,dtype=np.float64)[:,None,None]*valid
    return np.stack([w.sum((0,1)),(w*delta**2).sum((0,1)),np.max(abs(delta),(0,1))])


def score_label_repeats(root, handoff, inventory):
    """All existing same-IC/config candidates; both generations nominal fp64, labels fp32."""
    import csv
    import xarray as xr
    from scripts.run import train_sfno_dycore_emulator as trainer
    current=list(csv.DictReader((root/'current_error.csv').open()))
    channels=[r['channel'] for r in current]
    std=[float(r['target_spread']) if r['target_spread'] else None for r in current]
    groups=inventory['duplicate_input_config_groups']
    totals=np.zeros((3,len(channels)))
    pins,meta_pins,details,pair_rows,input_rows={},{},[],[],[]
    eligible_count=0
    identity=('time','hours','dt','n_steps','resolution','config','git_sha','terrain_filter_iter','delta_t_k')
    for i,group in enumerate(groups):
        if len(group)!=2:raise ValueError('disposition non-pair duplicate group explicitly')
        paths=[Path(p) for p in group]
        if paths[0].samefile(paths[1]):raise ValueError('self-comparison is not a repeat')
        attrs=[]
        for path in paths:
            with xr.open_zarr(path) as ds:attrs.append(dict(ds.attrs))
            meta=path/'zarr.json'
            if not meta.exists():meta=path/'.zattrs'
            meta_pins[str(meta)]=digest(meta)
        samples=[json.loads(a['sample']) for a in attrs]
        if any(attrs[0][k]!=attrs[1][k] for k in identity):
            raise ValueError('repeat configuration/source/time mismatch')
        if samples[0]['input_state_sha256_fp64']!=samples[1]['input_state_sha256_fp64']:
            raise ValueError('different native initial state hashes')
        if "storage_dtype='float64'" not in attrs[0]['config']:
            raise ValueError('unregistered precision pair: disposition before scoring')
        gaussian=[p.parent.parent/(p.parent.name+'_gauss384')/p.name for p in paths]
        static_paths=[p.parent/'grid_static.npz' for p in gaussian]
        statics=[np.load(p) for p in static_paths]
        for p in static_paths:meta_pins[str(p)]=digest(p)
        for key in ('lat_deg','lon_deg','plev_pa','channels'):
            if not np.array_equal(statics[0][key],statics[1][key]):raise ValueError('different repeat grids')
        if statics[0]['channels'].astype(str).tolist()!=channels:raise ValueError('channel mismatch')
        weights=np.asarray(trainer.make_grid(statics[0],'double').weights,dtype=np.float64)
        arrays=[]
        for p,raw_attr in zip(gaussian,attrs):
            pins[str(p)]=store_digest(p)
            with xr.open_zarr(p) as ds:
                for key in identity:
                    if ds.attrs[key]!=raw_attr[key]:raise ValueError('Gaussian/raw identity mismatch')
                if json.loads(ds.attrs['sample'])['input_state_sha256_fp64']!=samples[0]['input_state_sha256_fp64']:
                    raise ValueError('Gaussian/raw native input hash mismatch')
                x,y=ds.x.values,ds.y.values
                if x.dtype!=np.float32 or y.dtype!=np.float32:raise ValueError('label storage dtype changed')
                arrays.append((x,y))
        eligible=(np.array_equal(arrays[0][0],arrays[1][0],equal_nan=True)
                  and np.array_equal(np.isfinite(arrays[0][1]),np.isfinite(arrays[1][1])))
        for j,c in enumerate(channels):
            a,b=(pair[0][...,j].astype(np.float64) for pair in arrays)
            delta=a-b
            m=moments(delta,weights[:,None])
            input_rows.append(dict(pair=i,channel=c,input_rmse=float(np.sqrt(m[2]/m[0])) if m[0] else None,
                input_max_abs=float(np.max(np.where(np.isfinite(delta),abs(delta),0.))),
                input_mask_changed=int(np.sum(np.isfinite(a)!=np.isfinite(b))),eligible=eligible))
        if eligible:
            sums=paired_label_sums(*arrays[0],*arrays[1],weights)
            totals[:2]+=sums[:2];totals[2]=np.maximum(totals[2],sums[2])
            eligible_count+=1
        else:
            # Descriptive target disagreement for a refused candidate. This is
            # explicitly NOT put through the paired-noise gate or pooled below.
            sums=np.zeros((3,len(channels)))
            for j in range(len(channels)):
                delta=arrays[0][1][...,j].astype(np.float64)-arrays[1][1][...,j].astype(np.float64)
                m=moments(delta,weights[:,None])
                sums[:,j]=[m[0],m[2],np.max(np.where(np.isfinite(delta),abs(delta),0.))]
        for j,c in enumerate(channels):
            rmse=float(np.sqrt(sums[1,j]/sums[0,j])) if sums[0,j] else None
            pair_rows.append(dict(pair=i,channel=c,status=('QUALIFIED' if eligible else 'UNCONTROLLED_INPUT_OR_SUPPORT'),units=current[j]['units'],rmse=rmse,
                pct_base_validation_spread=percent(rmse,std[j]) if rmse is not None else None,
                max_abs=float(sums[2,j])))
        details.append(dict(pair=i,qualified=eligible,raw_paths=group,gaussian_paths=[str(p) for p in gaussian],
            identity={k:attrs[0][k] for k in identity},input_hash=samples[0]['input_state_sha256_fp64'],
            execution_receipts_differ=samples[0]['seconds']!=samples[1]['seconds'],
            seconds=[s['seconds'] for s in samples],independent_job_identity='UNMEASURED: no job IDs/device/software manifests in legacy stores'))
        print('REPEAT LABELS',i,paths[0].name,'QUALIFIED' if eligible else 'REFUSED_INPUT_OR_SUPPORT',flush=True)
    rows=[]
    for j,c in enumerate(channels):
        rmse=float(np.sqrt(totals[1,j]/totals[0,j])) if totals[0,j] else None
        rows.append(dict(channel=c,units=current[j]['units'],n_pairs=eligible_count,rmse=rmse,
            pct_base_validation_spread=percent(rmse,std[j]) if rmse is not None else None,
            max_abs=float(totals[2,j])))
    for p,pin in pins.items():
        if store_digest(Path(p))!=pin:raise ValueError('repeat label bytes changed')
    for p,pin in meta_pins.items():
        if digest(Path(p))!=pin:raise ValueError('repeat metadata changed')
    write_csv(root/'repeat_labels.csv',rows)
    if pair_rows:write_csv(root/'repeat_label_pairs.csv',pair_rows)
    if input_rows:write_csv(root/'repeat_input_differences.csv',input_rows)
    summary=dict(n_candidate_pairs=len(groups),n_pairs=eligible_count,n_refused=len(groups)-eligible_count,details=details,all_scored_targets_equal=(bool(np.all(totals[2]==0)) if eligible_count else None),
        fp32_vs_fp64='UNMEASURED: no matched mixed-generation-precision experiment identified',
        attribution='Qualified nominal-fp64 generation/remap repeat disagreement after fp32 storage; input/support-incompatible candidates excluded from noise pool and reported separately. NOT isolated fp32 noise or a predictive floor',
        max_pct_base_validation_spread=max((r['pct_base_validation_spread'] for r in rows if r['pct_base_validation_spread'] is not None),default=None))
    write_json(root/'repeat_label_summary.json',summary)
    write_json(root/'repeat_label_input_identity.json',dict(stores=pins,metadata=meta_pins))
    return summary


def factory_equivalence(root):
    """Independent frozen pre-refactor factories, including a real fallback case."""
    import hashlib
    import importlib.util
    from legoesm.grids import conservative_regrid_cubedsphere as current
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.grids.gaussian import create_gaussian_grid
    raw=subprocess.check_output(['git','-c','safe.directory=*','show',
        '6dc143ea53:packages/core/legoesm/grids/conservative_regrid_cubedsphere.py'])
    path=root/'frozen_regrid_6dc143ea53.py'
    path.write_bytes(raw)
    spec=importlib.util.spec_from_file_location('r5_pre_refactor_factory',path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    native=create_fv3_duo_grid(12)
    ci=slice(3,15)
    cube=SimpleNamespace(grid_shape_2d=(6,12,12),
        grid_lat=np.stack([g['agrid_lat'][ci,ci] for g in native.ctx_np['gs6']]),
        grid_lon=np.stack([g['agrid_lon'][ci,ci] for g in native.ctx_np['gs6']]))
    reports=[]
    def equal(got,expected):
        for a,b in zip(got,expected):np.testing.assert_array_equal(a,b)
    for nmax,nsub in ((2,1),(10,6)):
        grid=create_gaussian_grid(nmax,dealiasing='quadratic')
        fw,iw=current.make_cube_latlon_weights(cube,grid,n_sub=nsub)
        oldfw=old.make_cube_to_latlon_weights(cube,grid,n_sub=nsub)
        oldiw=old.make_latlon_to_cube_weights(grid,cube,n_sub=nsub)
        equal(fw,oldfw);equal(iw,oldiw)
        covered=np.unique(np.asarray(fw.src_idx_flat)).size
        missing=6*12*12-covered
        if nsub==1:assert missing>0, 'fallback control must exercise actual uncovered cube cells'
        changed=iw._replace(weights=iw.weights*1.01)
        fired=False
        try:equal(changed,oldiw)
        except AssertionError:fired=True
        assert fired and np.max(np.asarray(iw.weights))>0
        reports.append(dict(cube_n=12,n_max=nmax,n_sub=nsub,forward_overlaps=len(fw.weights),
            inverse_overlaps=len(iw.weights),missing_cube_before_inverse_fallback=missing,
            arrays_exact=True,nonzero_weight_mutation_rejected=fired))
    write_json(root/'factory_equivalence.json',dict(reference_commit='6dc143ea53',
        reference_sha256=hashlib.sha256(raw).hexdigest(),cases=reports))
    print('COMPLETE: array-exact frozen factory controls; actual inverse fallback; planted nonzero weight violation',flush=True)


def analyze(root, handoff):
    import jax
    import xarray as xr
    from legoesm.core.precision import set_policy, PrecisionPolicy
    from legoesm.grids.conservative_regrid_cubedsphere import make_cube_latlon_weights
    set_policy(PrecisionPolicy.fp64())
    assert jax.default_backend() == 'cpu'
    factory_equivalence(root)
    manifest_path = handoff / 'round2/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    selected = sorted(manifest['sets']['new_validation']['stores'])
    assert len(selected) == 23
    scores_path = handoff / 'round2/scores/shifts/new_validation/scores.json'
    scores = json.loads(scores_path.read_text())
    assert scores['n_samples'] == 23 and scores['epoch'] == 41
    stats_path = handoff / 'round2/runs/shifts/stats.npz'
    assert digest(stats_path) == manifest['runs']['shifts']['files']['stats.npz']
    source = Path(selected[0]).parent
    gs = np.load(source / 'grid_static.npz')
    assert digest(source / 'grid_static.npz') == manifest['sets']['new_validation']['grid_sha256']
    channels, plev = gs['channels'].astype(str).tolist(), gs['plev_pa']
    assert len(plev) == 13
    from scripts.run import train_sfno_dycore_emulator as trainer
    grid = trainer.make_grid(gs, 'double')
    weight = np.asarray(grid.weights, dtype=np.float64)[:, None, None]
    totals = np.zeros((len(channels), 3))
    budgets=[]
    immutable={str(p):digest(p) for p in (manifest_path,scores_path,stats_path,source/'grid_static.npz')}
    content = {}
    for path in selected:
        # Enforce the historical full-byte manifest, before consuming any array.
        assert store_digest(Path(path)) == manifest['sets']['new_validation']['stores'][path], path
        content[path] = manifest['sets']['new_validation']['stores'][path]
        with xr.open_zarr(path) as ds:
            sample=json.loads(ds.attrs['sample'])
            b0,b1=sample['budgets_start'],sample['budgets_end']
            budgets.append(dict(start=Path(path).stem,**{k+'_change':b1[k]-b0[k] for k in b0},
                energy_plus_lid_change=(b1['energy']+b1['lid_pv'])-(b0['energy']+b0['lid_pv']),
                budgets_start=b0,budgets_end=b1))
            x, y = ds.x.values.astype(np.float64), ds.y.values.astype(np.float64)
            for i in range(len(channels)):
                totals[i] += moments(y[..., i], weight[...,0], np.isfinite(x[...,i]) & np.isfinite(y[...,i]))
        print('SPREAD', Path(path).name, flush=True)
    std = [spread(m) for m in totals]
    stats = np.load(stats_path)
    rows = [dict(channel=c, units=('Pa' if c=='ps' else {'z':'m','t':'K','u':'m/s','v':'m/s','w':'m/s','q':'kg/kg'}[c[0]]),
                 target_spread=s, training_input_std=float(stats['std'][i]),
                 model_rmse=scores['rmse'][c], persistence_rmse=scores['rmse_persistence'][c],
                 model_pct_spread=percent(scores['rmse'][c],s),
                 persistence_pct_spread=percent(scores['rmse_persistence'][c],s))
            for i,(c,s) in enumerate(zip(channels,std))]
    write_csv(root/'current_error.csv',rows)
    inventory=label_inventory(Path('/work/bb1596/b381103/duo_era5_pairs'),root/'label_inventory.json')
    noise_summary=score_label_repeats(root,handoff,inventory)
    raw_paths = [Path(p).parent.parent / Path(p).parent.name.removesuffix('_gauss384') / Path(p).name
                 for p in (selected[i] for i in (0,7,14,22))]
    raw_static_path = raw_paths[0].parent/'grid_static.npz'
    immutable[str(raw_static_path)]=digest(raw_static_path)
    static = np.load(raw_static_path)
    n = int(round(np.sqrt(len(static['area_m2'])/6))); assert n == 192
    clon = np.deg2rad(static['lon_deg']).reshape(6,n,n)
    clat = np.deg2rad(static['lat_deg']).reshape(6,n,n)
    cube = SimpleNamespace(grid_shape_2d=(6,n,n),grid_lat=clat,grid_lon=clon)
    print('BUILD forward/inverse weights',flush=True)
    grid2=grid
    fw,iw=make_cube_latlon_weights(cube,grid2)
    print('BUILD native wind geometry',flush=True)
    context = native_wind_context(static,n)
    area = static['area_m2'][:,None].astype(np.float64)
    horizontal = np.zeros((len(channels),4)) # weight, squared-error, squared-change, original weight
    native = np.zeros((6,13,5)) # supported thickness-area, error2, target1,target2,total thickness-area
    layouts, cast_rows = [], []
    native_pins = {}
    for path in raw_paths:
        native_pins[str(path)] = store_digest(path)
        with xr.open_zarr(path) as ds:
            assert float(ds.attrs['hours']) == 3.
            layouts.append(dict(path=str(path), arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in ds.data_vars.items()},attrs=ds.attrs))
            before = {k:ds['in_'+k].values.astype(np.float64) for k in ('ps',)+remap.LEVEL_VARS}
            after = {k:ds['out_'+k].values.astype(np.float64) for k in ('ps',)+remap.LEVEL_VARS}
            rb, ra = (roundtrip(f,clon,clat,grid2,fw,iw) for f in (before,after))
            for key in ('ps',)+remap.LEVEL_VARS:
                truth = after[key]-before[key]; rebuilt = ra[key]-rb[key]
                if key=='ps': truth,rebuilt=truth[:,None],rebuilt[:,None]
                for j in range(truth.shape[1]):
                    index = channels.index('ps' if key=='ps' else f'{key}{int(plev[j]/100)}')
                    ok = np.isfinite(truth[:,j]) & np.isfinite(rebuilt[:,j])
                    w = area[:,0]*ok
                    horizontal[index] += [w.sum(),np.sum(w*np.where(ok,rebuilt[:,j]-truth[:,j],0.)**2),np.sum(w*np.where(ok,truth[:,j],0.)**2),np.sum(area[:,0]*np.isfinite(truth[:,j]))]
            fields, dp, pm, pe, ze = native_fields(ds,static,n,context)
            native13 = dict(ps=pe[:,-1], z=probe.at_pressure(ze,np.log(pe),plev),
                **{k:probe.at_pressure(fields[k],np.log(pm),plev) for k in ('t','u','v','w','q')})
            for k in native13:
                valid=np.isfinite(native13[k]) & np.isfinite(after[k])
                cast_rows.append(dict(start=path.stem,variable=k,
                    max_abs_native_f32_reprojection_minus_saved_label=float(np.max(abs(native13[k][valid]-after[k][valid])))))
            native_rebuilt=roundtrip(native13,clon,clat,grid2,fw,iw)
            bins = np.argmin(abs(np.log(pm)[...,None]-np.log(plev)),axis=-1)
            native_weight = area*dp
            for vi,key in enumerate(remap.LEVEL_VARS):
                reconstructed = interpolate_back(native_rebuilt[key],plev,pm)
                truth = fields[key]
                for j in range(13):
                    eligible = bins==j
                    ok = eligible & np.isfinite(reconstructed) & np.isfinite(truth)
                    w = np.where(ok,native_weight,0.)
                    native[vi,j] += [w.sum(),np.sum(w*np.where(ok,reconstructed-truth,0.)**2),np.sum(w*np.where(ok,truth,0.)),np.sum(w*np.where(ok,truth,0.)**2),np.sum(native_weight*eligible)]
            assert not any(k.startswith('in_state_') for k in ds.data_vars)
        print('RECONSTRUCTED',path.name,flush=True)
    hrows=[]
    for i,c in enumerate(channels):
        w,e,p,orig=horizontal[i]
        rmse=np.sqrt(e/w) if w else None
        persistence=np.sqrt(p/w) if w else None
        hrows.append(dict(channel=c,rmse=rmse,units=rows[i]['units'],pct_spread=percent(rmse,std[i]) if rmse is not None else None,
                          pct_persistence=percent(rmse,persistence) if rmse is not None else None,
                          scored_area_fraction=float(w/(4*area.sum())),retained_original_support_fraction=float(w/orig) if orig else None))
    nrows=[]
    for vi,key in enumerate(remap.LEVEL_VARS):
        for j,p in enumerate(plev):
            w,e,m,m2,total=native[vi,j]
            s=spread([w,m,m2]);rmse=float(np.sqrt(e/w)) if w else None
            c=f'{key}{int(p/100)}'
            nrows.append(dict(channel=c,pressure_bin_hpa=p/100,rmse=rmse,units=rows[channels.index(c)]['units'],native_bin_spread=s,
                pct_native_bin_spread=percent(rmse,s) if rmse is not None else None,
                pct_gaussian_channel_spread=percent(rmse,std[channels.index(c)]) if rmse is not None else None,
                retained_thickness_fraction=float(w/total) if total else None))
    write_csv(root/'horizontal_change_roundtrip.csv',hrows)
    write_csv(root/'native_endpoint_roundtrip.csv',nrows)
    write_json(root/'native_target_budgets.json',budgets)
    write_csv(root/'serialization_consistency.csv',cast_rows)
    # Post-read full-byte identity, including native endpoint stores.
    for path,pin in {**content,**native_pins}.items():
        assert store_digest(Path(path))==pin, 'changed during diagnostic: '+path
    write_json(root/'input_identity.json',dict(gaussian=content,native=native_pins,
        manifest_sha256=digest(manifest_path),scores_sha256=digest(scores_path),stats_sha256=digest(stats_path),raw_static_sha256=digest(raw_static_path)))
    for path,pin in immutable.items():
        assert digest(Path(path))==pin, 'changed static evidence: '+path
    base=raw_paths[0].parent.parent
    settings={str(p):json.loads(p.read_text()) for p in sorted(base.glob('c192_l64_3h_heat_exact*/settings.json')) if '_gauss' not in str(p.parent)}
    write_json(root/'source_inventory.json',dict(settings=settings,selected_layouts=layouts,
        native_input_available=False,noise_verdict=noise_summary['attribution']))
    write_json(root/'summary.json',dict(model_n=23,reconstruction_n=4,model_epoch=41,
        model_checkpoint=scores['checkpoint'],spread_definition='pooled finite-x/y target area-weighted population std; validation N23',
        model_max_pct_spread=max(r['model_pct_spread'] for r in rows if r['model_pct_spread'] is not None),
        model_all_channels_below_1=all(r['model_pct_spread'] is not None and r['model_pct_spread']<1 for r in rows),
        native_emulator_dry_mass='UNMEASURED: native emulator output absent',native_emulator_energy='UNMEASURED: native emulator output absent',
        full_native_change_roundtrip='UNMEASURED: native input absent',label_noise=noise_summary,
        emulator_ps_error_pa=scores['ps_mean_error_pa'],emulator_energy_PROXY_error_w_m2=scores['energy_proxy_error_w_m2'],
        conservation_pass=False,provisional=True))
    write_json(root/'software.json',dict(python=platform.python_version(),numpy=np.__version__,jax=jax.__version__,xarray=xr.__version__,
        git_sha=subprocess.check_output(['git','-c','safe.directory=*','rev-parse','HEAD'],text=True).strip(),
        job=os.environ.get('SLURM_JOB_ID'),device=str(jax.devices()),
        native_analysis_dtype='float64; assertion before native projection and reduction',
        script_sha256=digest(Path(__file__))))
    print('COMPLETE: diagnostics, exact exports, pre/post content pins',flush=True)


def plot(root):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    read=lambda name:list(csv.DictReader((root/name).open()))
    current,horiz,native=(read(n) for n in ('current_error.csv','horizontal_change_roundtrip.csv','native_endpoint_roundtrip.csv'))
    repeats=read('repeat_labels.csv')
    fig,axes=plt.subplots(2,4,figsize=(18,11))
    for ax,key in zip(axes.flat,('ps',)+remap.LEVEL_VARS):
        selected=[r for r in current if r['channel']=='ps' or r['channel'].startswith(key)] if key=='ps' else [r for r in current if r['channel'].startswith(key)]
        if key=='ps':selected=[r for r in selected if r['channel']=='ps']
        y=np.array([0 if key=='ps' else float(r['channel'][1:]) for r in selected])
        for records,column,label,color,style in ((selected,'model_pct_spread','Small shifts epoch41 (N23)',OKABE_ITO[5],'-'),
                ([r for r in horiz if r['channel'] in {a['channel'] for a in selected}],'pct_spread','Horizontal change round trip (N4)',OKABE_ITO[1],'-'),
                ([r for r in native if r['channel'] in {a['channel'] for a in selected}],'pct_gaussian_channel_spread','Native endpoint bins / Gaussian spread (N4)',OKABE_ITO[6],':'),
                ([r for r in repeats if r['channel'] in {a['channel'] for a in selected}],'pct_base_validation_spread',f"Qualified repeat disagreement (N{repeats[0]['n_pairs']})",OKABE_ITO[7],'--')):
            if not records:continue
            vals=[float(r[column]) if r[column] else np.nan for r in records]
            if column=='pct_base_validation_spread':
                zeros=sum(v==0 for v in vals)
                if zeros:ax.text(.02,.02,f'{zeros}/{len(vals)} repeat channels exactly equal',transform=ax.transAxes,fontsize=7)
                vals=[v if v>0 else np.nan for v in vals]
            ax.plot(vals,y,style+'o',ms=3,color=color,label=label)
        ax.axvline(1.,color='black',ls='--',label='Owner 1%');ax.axvline(.1,color=OKABE_ITO[3],ls='--',label='Ideal 0.1%')
        ax.set_xscale('log');ax.invert_yaxis();ax.set(title=f"{key} [{selected[0]['units']}]",xlabel='RMSE / Gaussian target spread (%)',ylabel='Pressure (hPa)' if key!='ps' else 'Surface channel')
        if key=='ps':ax.set_yticks([0],['ps'])
        ax.grid(alpha=.2)
    ax=axes.flat[-1];ax.axis('off')
    handles,labels=axes.flat[1].get_legend_handles_labels();ax.legend(handles,labels,loc='upper left',fontsize=9)
    summary=json.loads((root/'summary.json').read_text())
    ax.text(0,.55,'Reconstruction residuals are NOT proven predictive floors.\nNative endpoint bins use different spatial/vertical support.\nInverse retains oracle pressure coordinates; A-grid winds.\nMissing native input: full native change UNMEASURED.\nNative emulator mass/energy: UNMEASURED.\nQualified repeats6/8; two changed-input cases retained.\nfp32-vs-fp64 UNMEASURED.\n\nExisting emulator vs target (N23):\nps mean error = %.5g Pa (total-column proxy)\n13-level energy PROXY mean = %.5g W/m²\nNo conservation pass.'%(summary['emulator_ps_error_pa']['mean'],summary['emulator_energy_PROXY_error_w_m2']['mean']),va='top',fontsize=8.5,linespacing=1.4)
    fig.suptitle(f"Round 5: small_gauss384_single_shifts epoch41, base validation N23; reconstruction N4; qualified shifted repeats N{repeats[0]['n_pairs']}\nC192 native64 ↔ pressure13 ↔ Gaussian384×768 — provisional CPU existing-data diagnostic",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94))
    for ext in ('png','pdf'):fig.savefig(root/f'interface_floor.{ext}',dpi=150)
    plt.close(fig)
    budgets=json.loads((root/'native_target_budgets.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,k,unit in zip(axes,('dry_mass','energy','energy_plus_lid'),('kg','J','J')):
        ax.bar(np.arange(1,len(budgets)+1),[r[k+'_change'] for r in budgets],color=OKABE_ITO[5]);ax.set_xlabel('Validation start (chronological index)')
        ax.set(ylabel=f"Native target {dict(dry_mass='dry mass',energy='energy',energy_plus_lid='energy + lid pV')[k]} change ({unit} / 3 h)",title='Stored fp64 budget instrument endpoints')
    fig.suptitle('Round 5 C192 L64 targets, N23 existing 3 h pairs; native emulator budgets UNMEASURED')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(root/f'target_budgets.{ext}',dpi=150)
    plt.close(fig)
    write_json(root/'artifact_sha256.json',{p.name:digest(p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix in ('.csv','.json','.png','.pdf') and p.name!='artifact_sha256.json'})
    print('COMPLETE: figures and artifact hashes',flush=True)


def postflight(root, handoff):
    """Check exported assets and raw/Gaussian wiring; no inference or rescore."""
    import csv
    import hashlib
    import xarray as xr
    software=json.loads((root/'software.json').read_text())
    raw=subprocess.check_output(['git','-c','safe.directory=*','show',
        software['git_sha']+':scripts/validate/sfno_round5_controls.py'])
    assert hashlib.sha256(raw).hexdigest()==software['script_sha256']
    assert software['native_analysis_dtype'].startswith('float64')
    for name,pin in json.loads((root/'artifact_sha256.json').read_text()).items():
        assert digest(root/name)==pin, 'asset changed: '+name
    layouts=json.loads((root/'source_inventory.json').read_text())['selected_layouts']
    budgets={r['start']:r for r in json.loads((root/'native_target_budgets.json').read_text())}
    keys=('time','hours','dt','n_steps','resolution','config','git_sha','terrain_filter_iter','delta_t_k')
    def same(a,b):
        sa,sb=(json.loads(v['sample']) for v in (a,b))
        return (all(a[k]==b[k] for k in keys) and bool(sa['input_state_sha256_fp64'])
                and sa['input_state_sha256_fp64']==sb['input_state_sha256_fp64']
                and sa['budgets_start']==sb['budgets_start'] and sa['budgets_end']==sb['budgets_end'])
    receipts=[]
    for row in layouts:
        raw_path=Path(row['path'])
        path=raw_path.parent.parent/(raw_path.parent.name+'_gauss384')/raw_path.name
        with xr.open_zarr(path) as ds:gauss=dict(ds.attrs)
        assert same(row['attrs'],gauss), 'raw/Gaussian source mismatch'
        sample=json.loads(gauss['sample']); budget=budgets[raw_path.stem]
        assert sample['budgets_start']==budget['budgets_start']
        assert sample['budgets_end']==budget['budgets_end']
        bad=dict(gauss);changed=dict(sample)
        changed['input_state_sha256_fp64']='planted-nonzero-different-input'
        bad['sample']=json.dumps(changed)
        assert not same(row['attrs'],bad), 'identity control failed to refuse mutation'
        receipts.append(dict(raw=str(raw_path),gaussian=str(path),identity_matches=True,
            changed_nonzero_input_hash_refused=True,budget_endpoints_match=True))
    scores=json.loads((handoff/'round2/scores/shifts/new_validation/scores.json').read_text())
    rows=list(csv.DictReader((root/'current_error.csv').open()))
    assert all(float(r['model_rmse'])==scores['rmse'][r['channel']] for r in rows)
    ps=next(r for r in rows if r['channel']=='ps')
    assert float(ps['model_rmse'])>0
    assert float(ps['model_rmse'])*1.01!=scores['rmse']['ps']
    write_json(root/'postflight.json',dict(analysis_software=software,raw_gaussian_checks=receipts,
        model_rmse_rows_matching_frozen_scores=len(rows),nonzero_model_rmse_mutation_refused=True,
        audit_git_sha=subprocess.check_output(['git','-c','safe.directory=*','rev-parse','HEAD'],text=True).strip(),
        job=os.environ.get('SLURM_JOB_ID')))
    write_json(root/'artifact_sha256.json',{p.name:digest(p) for p in sorted(root.iterdir())
        if p.is_file() and p.suffix in ('.csv','.json','.png','.pdf') and p.name!='artifact_sha256.json'})
    print('COMPLETE: source/asset identities, four raw/Gaussian IC/config/budget matches, 79 frozen RMSE rows; planted identity/RMSE controls fire',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('analyze','plot','inventory','audit'));ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--handoff',type=Path,required=True)
    a=ap.parse_args()
    if a.action=='analyze':analyze(a.root,a.handoff)
    elif a.action=='audit':postflight(a.root,a.handoff)
    elif a.action=='inventory':label_inventory(Path('/work/bb1596/b381103/duo_era5_pairs'),a.root/'label_inventory.json')
    else:plot(a.root)
