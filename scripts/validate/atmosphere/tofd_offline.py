"""Build the voted CAM SGH30 asset and check TOFD on production checkpoints.

Run through sbatch only. This is an instantaneous consistency check, not a
forecast. References/acceptance are pre-registered in docs/atmosphere/tofd/PREREG.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import datetime
import xarray as xr

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.field import Field
from legoesm.core.state import HydrostaticState
from legoesm.core.precision import PrecisionPolicy, set_policy, weighted_mean
from legoesm.grids.topography import (
    build_tofd_sgh30_asset, load_tofd_sgh30, tofd_mesh_sha256,
)
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.grids.vertical import create_hybrid_coordinate
from legoesm.atmosphere.physics.tofd import TOFDParameters, make_tofd_physics


_SOURCE_SHA256 = '52eeed85b744338998987c01dbf84419c505023233fb1232db5a4b45a437924b'
_ASSET_SHA256 = '525f93a717ba618ed1f659f370b2e7b56eceab66ed0449cdc6d869e3a13be327'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir',type=Path)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--asset-only', action='store_true',
                        help='Build/validate SGH30 without forecast checkpoints')
    parser.add_argument('--source-file', type=Path,
                        help='Pinned CESM FV source (required for --asset-only)')
    parser.add_argument('--asset-dir',required=True,type=Path)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run via sbatch; never compute on login node')
    if args.asset_only:
        if args.source_file is None:
            parser.error('--asset-only requires --source-file')
    elif args.evidence_dir is None or args.run_dir is None:
        parser.error('checkpoint mode requires --evidence-dir and --run-dir')
    set_policy(PrecisionPolicy.fp64())
    args.asset_dir.mkdir(parents=True,exist_ok=True)
    source=args.source_file or (args.evidence_dir/'fv0.9x1.25-gtopo30-cam_fv_smooth-intermediate_ncube3000-no_anisoSGH.nc')
    if hashlib.sha256(source.read_bytes()).hexdigest() != _SOURCE_SHA256:
        raise ValueError('source checksum mismatch')
    mesh=create_voronoi_mesh(6,lloyd_iterations=50)
    mesh_sha=tofd_mesh_sha256(mesh)
    copy=args.asset_dir/source.name
    if not copy.exists(): shutil.copyfile(source,copy)
    source_sha=hashlib.sha256(copy.read_bytes()).hexdigest()
    if source_sha != _SOURCE_SHA256:
        raise ValueError('copied source checksum mismatch')
    copy.with_suffix(copy.suffix+'.sha256').write_text(source_sha+'  '+copy.name+'\n')
    asset=args.asset_dir/f'sgh30_cam_a03b84b7c4_{mesh_sha}_bilinear_variance.nc'
    if asset.exists():
        # Reuse the immutable artifact on a rerun, validating its recorded hash.
        sha=asset.with_suffix(asset.suffix+'.sha256').read_text().split()[0]
    else:
        sha=build_tofd_sgh30_asset(mesh,copy,asset)
    mesh=mesh._replace(tofd_sgh30=load_tofd_sgh30(mesh,str(asset),sha))
    with xr.open_dataset(copy) as source_ds:
        source_metadata=dict(source_ds.SGH30.attrs)
    if args.asset_only:
        # Same fixed mesh/source as the comparison deck; never accept an
        # untrusted sidecar as the canonical distribution checksum.
        if sha != _ASSET_SHA256:
            raise ValueError(f'canonical SGH30 asset checksum mismatch: {sha}')
        receipt = {
            'asset': str(asset), 'sha256': sha, 'mesh_sha256': mesh_sha,
            'source_sha256': source_sha, 'source_variable': 'SGH30',
            'source_url': 'https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/atm/cam/topo/'+copy.name,
            'cam_commit': 'a03b84b7c4e34f965b115686f22a043b85739e56',
            'remap_method': 'periodic_polar_bilinear_on_variance',
            'mesh_recipe': {'subdivision_level': 6, 'lloyd_iterations': 50, 'precision': 'fp64'},
            'implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip(),
            'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'tracked_tree_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no']).strip()),
            'versions': {'numpy': np.__version__, 'xarray': xr.__version__, 'python': sys.version},
            'slurm_job': os.environ['SLURM_JOB_ID'],
            'command': [sys.executable]+sys.argv,
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        # Keep the original campaign provenance beside any staged copy.
        asset.with_suffix(asset.suffix+'.staging.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps(receipt, indent=2), flush=True)
        return
    out=args.evidence_dir/'impl'
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((args.run_dir/'experiment_config.json').read_text())
    dt=float(cfg['dycore']['dt'])*int(cfg['physics_update_steps'])
    receipt={'asset':str(asset),'sha256':sha,'mesh_sha256':mesh_sha,'source_sha256':source_sha,
             'remap_method':'periodic_polar_bilinear_on_variance','dt_physics_s':dt,
             'slurm_job':os.environ['SLURM_JOB_ID'],
             'implementation_commit':subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
             'source_url':'https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/atm/cam/topo/'+copy.name,
             'source_variable':'SGH30','source_metadata':source_metadata,
             'cam_commit':'a03b84b7c4e34f965b115686f22a043b85739e56',
             'command':[sys.executable]+sys.argv,
             'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'probe_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'tracked_tree_dirty':bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=no']).strip()),
             'snapshots':{}}
    asset.with_suffix(asset.suffix+'.provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')
    lines=['OFFLINE consistency check: instantaneous checkpoint TOFD only; no integration.',
           f'Physics interval {dt} s. Surface-gain stress magnitude [Pa].',
           'Local energy residual is horizontal transfer; global native budget closes.',
           'Region means reuse prior area*landfraction; scheme still applies to all cells.',
           'month region CAM_old_reference CAM_old_port BE_source applied_native applied/reference']
    for day,month in ((30,'Jan'),(210,'Jul')):
        path=args.run_dir/f'checkpoint_day_{day:04d}.npz'
        with np.load(path,allow_pickle=False) as ck:
            A,B=ck['meta_vgrid']
            sig=create_hybrid_coordinate(32,jnp.asarray(A),jnp.asarray(B),p_ref=constants.p_ref)
            def f(key,dims,units): return Field(data=jnp.asarray(ck[key]),name=key,dims=dims,units=units)
            state=HydrostaticState(u=f('u',('edge','level'),'m/s'),T=f('T',('cell','level'),'K'),
                p_s=f('p_s',('cell',),'Pa'),phis=f('phis',('cell',),'m2/s2'),
                tracers={'q_v':f('trc_q_v',('cell','level'),'kg/kg')})
        t=make_tofd_physics(dt)(state,mesh,sig)
        hard=make_tofd_physics(dt,TOFDParameters(wind_width_ms=0.))(state,mesh,sig)
        with np.load(args.evidence_dir/f'fields_{month}.npz') as prior:
            # Inventory keys rather than infer a saved-field alias.
            fl=prior['land_fraction']
            reference=prior['stress_magnitude']
            np.testing.assert_allclose(mesh.tofd_sgh30,prior['sgh30'],rtol=1e-12,atol=1e-15)
        port=np.hypot(t.tauu_tofd_cam_old.data,t.tauv_tofd_cam_old.data)
        port_hard=np.hypot(hard.tauu_tofd_cam_old.data,hard.tauv_tofd_cam_old.data)
        np.testing.assert_allclose(port_hard,reference,rtol=1e-12,atol=1e-15)
        applied=np.hypot(t.tauu_tofd.data,t.tauv_tofd.data)
        source_stress=np.hypot(t.tauu_tofd_source.data,t.tauv_tofd_source.data)
        weights=np.asarray(mesh.areaCell)*fl
        lat=np.rad2deg(mesh.latCell);lon=(np.rad2deg(mesh.lonCell)+180)%360-180
        masks={'global_land':fl>0,'mountains_SGH30_gt100m':(fl>0)&(np.asarray(mesh.tofd_sgh30)>100)}
        for name,(y0,y1,x0,x1) in {'Himalaya_Tibet':(25,40,65,105),'Rockies':(25,60,-130,-100),'Andes':(-55,10,-80,-65)}.items():
            mask=(fl>0)&(lat>=y0)&(lat<=y1)&(lon>=x0)&(lon<=x1)
            masks[name+'_land']=mask
            masks[name+'_mountain']=mask&(np.asarray(mesh.tofd_sgh30)>100)
        regions={}
        for name,mask in masks.items():
            r,p,b,a=[float(weighted_mean(jnp.asarray(x)[mask],jnp.asarray(weights)[mask])) for x in (reference,port,source_stress,applied)]
            regions[name]={'reference_old_Pa':r,'port_old_Pa':p,'BE_source_Pa':b,
                           'applied_native_Pa':a,'applied_over_old':a/r}
            lines.append(f'{month} {name} {r:.12g} {p:.12g} {b:.12g} {a:.12g} {a/r:.12g}')
        area=np.asarray(mesh.areaCell)
        global_res=float(np.sum(area*np.asarray(t.tofd_energy_residual.data)))
        global_heat=float(np.sum(area*np.asarray(t.tofd_ke_heat.data)))
        # Same preregistered roundoff scale, with both energy sides included.
        assert abs(global_res)<=64*np.finfo(np.float64).eps*max(1.,2*abs(global_heat))
        record={'checkpoint':str(path),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'regions':regions,'global_native_energy_residual_W':global_res,
                'global_heat_W':global_heat,'residual_over_heat':global_res/global_heat,
                'max_local_horizontal_transfer_W_m2':float(np.max(np.abs(t.tofd_energy_residual.data))),
                'smooth_old_stress_max_abs_gap_Pa':float(np.max(np.abs(port-port_hard))),
                'all_cell_applied_mean_Pa':float(np.sum(area*applied)/np.sum(area))}
        receipt['snapshots'][month]=record
        lines.append(f'{month}: global native residual/heat={global_res/global_heat:.12g}; residual={global_res:.12g} W; heat={global_heat:.12g} W')
        np.savez(out/f'applied_{month}.npz',**{k:np.asarray(getattr(t,k).data) for k in (
            'tauu_tofd','tauv_tofd','tofd_ke_heat','drag_tofd','du_tofd','dv_tofd','dT_tofd','tofd_energy_residual')})
    lines+=['KNOWN DIFFERENCES: smooth norm width .1 m/s; isolated BE (not full CAM diffusion/ksrfmin);',
            'mass-adjoint MPAS projection and native-work heat allocation; remapped FV variance, not native terrain.',
            'Applied stress differs from old-wind estimate through implicit damping and native projection.',
            'Production remains OFF. No coupled climate-response claim.']
    (out/'offline_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (out/'RESULT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__': main()
