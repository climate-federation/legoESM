"""Checkpoint census of the MPAS turbulence representation budget.

Run only through SLURM, using pytest on this file (production CLUBB first).
EDGEKE_PHASE names receipts in the campaign's i_edgeke directory. No forecast
steps or checkpoint writes. Cases: days 30, 180, 365 of pair5y_default_m2.

Preregistered: report area means of dry cp*T + native finite-step KE minus
sensible/latent-enthalpy-correction flux, moist enthalpy residual, applied
momentum minus exported surface stress, and bridge-minus-backend energy.
A bridge defect is confirmed when its residual exceeds 64 eps times the
sum-absolute budget scale; refuted when within that roundoff bound. The fix
must put the bridge residual within the same bound, without erasing backend
residuals. Stationary boundary mechanical work is zero: atmospheric drag
work thermalized by a backend is internal conversion, not a second boundary
loss. No whole-model/climate or all-backend total-closure claim is made.

The known-answer test is run before the checkpoint census: zero wind, imposed
heat flux, and a planted nonzero heat error validate units, weights and signs.
"""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics._shared import ke_dissipation_heating
from legoesm.atmosphere.physics.combined import PhysicsConfig
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.turbulence import integration as bridge
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.core.field import Field
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d, cell_to_edge_avg_3d
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.core.state import HydrostaticState
from legoesm.grids.factory import create_grid
from legoesm.grids.vertical import make_cam6_l32_levels
from legoesm.grids.voronoi import reconstruct_cell_velocity, cell_vector_to_edge_normal

# The moist budget defines its energy with constant latent heats, as the model's ledger does.
_L_V, _L_F = constants.L_v, constants.L_f  # latent-ok: reference energy definition

RUN = Path('/work/bb1596/b381103/diffESM/amip_main_2026-12/pair5y_default_m2')
EVIDENCE = Path('/scratch/b/b381103/issue_logs/campaign_2026-12-24/i_edgeke')
# Same set as get_turbulence_fn, production scheme first; 'none' is tested too.
SCHEMES = ('clubb', 'smagorinsky', 'louis', 'tke', 'mynn25', 'clubb_lite',
           'holtslag_boville', 'ysu', 'edmf', 'ifs_vdf', 'icon_turb', 'icon_vdiff', 'none')
DAYS = (30, 180, 365)


def area_mean(column, mesh):
    return jnp.sum(mesh.areaCell * column) / jnp.sum(mesh.areaCell)


def native_edge_work(u_edge, du_edge, mass_cell, mesh, dt):
    """Independent global native finite-increment work, without KE subtraction.

    This is the bilinear expansion of native KE storage, using the existing
    edge mass average. It uses neither cell wind reconstruction nor the heat
    helper. Units W/m2; positive is kinetic energy gained by the atmosphere.
    """
    mass_edge=cell_to_edge_avg_3d(mass_cell,mesh)
    edge_area=(mesh.dcEdge*mesh.dvEdge)[:,None]
    return jnp.sum(edge_area*mass_edge*du_edge*(u_edge+.5*dt*du_edge))/jnp.sum(mesh.areaCell)


def budget(state, tendency, mesh, coord, dt, column_output=None):
    """Native edge bilinear work, independent of source-cell heat allocation.

    The rounded wind/storage subtraction remains a separate diagnostic: its
    resolution scales with old KE, rather than with the much smaller work.
    """
    mass = coord.layer_thickness_dp(state.p_s.data) / constants.g
    def integrate(x):
        return area_mean(jnp.sum(mass * x, axis=-1), mesh)
    u, v = reconstruct_cell_velocity(state.u.data, mesh)
    un, vn = reconstruct_cell_velocity(state.u.data + dt*tendency.du_dt.data, mesh)
    native_work = (kinetic_energy_cell_3d(state.u.data + dt*tendency.du_dt.data, mesh)
                   - kinetic_energy_cell_3d(state.u.data, mesh)) / dt
    edge_work=native_edge_work(state.u.data,tendency.du_dt.data,mass,mesh,dt)
    storage_work=integrate(native_work)
    heating = constants.c_pd * tendency.dT_dt.data
    sh = (jnp.zeros_like(state.p_s.data) if tendency.shflx_sfc is None
          else tendency.shflx_sfc.data)
    lh = (jnp.zeros_like(sh) if tendency.lhflx_sfc is None else tendency.lhflx_sfc.data)
    ev = (jnp.zeros_like(sh) if tendency.evap_sfc is None else tendency.evap_sfc.data)
    # Positive up into atmosphere. This dry boundary is what the common
    # latent_enthalpy_correction uses, NOT the entire latent surface flux.
    dry_flux = area_mean(sh + lh - _L_V*ev, mesh)
    dry = integrate(heating) + edge_work - dry_flux
    latent = jnp.zeros_like(heating)
    for key, coefficient in (('q_v', _L_V), ('q_i', -_L_F)):
        raw = (tendency.tracer_tendencies or {}).get(key)
        if raw is not None:
            latent = latent + coefficient * getattr(raw, 'data', raw)
    result = dict(dry_residual_Wm2=dry,
                  moist_residual_Wm2=integrate(heating+latent)+edge_work-area_mean(sh+lh, mesh),
                  heat_Wm2=integrate(heating), native_ke_Wm2=edge_work,
                  native_ke_storage_Wm2=storage_work,
                  storage_minus_edge_Wm2=storage_work-edge_work,
                  dry_surface_flux_Wm2=dry_flux, surface_work_Wm2=0.)
    for label, old, new, stress in (('u', u, un, tendency.taux_sfc),
                                    ('v', v, vn, tendency.tauy_sfc)):
        tau = jnp.zeros_like(sh) if stress is None else stress.data
        result[f'momentum_{label}_Pa'] = integrate((new-old)/dt)+area_mean(tau,mesh)
        result[f'momentum_{label}_roundoff_Pa'] = 64*np.finfo(np.float64).eps*jnp.maximum(
            1.,integrate((jnp.abs(new)+jnp.abs(old))/dt)+area_mean(jnp.abs(tau),mesh))
    if column_output is not None:
        du, dv = column_output.du_dt, column_output.dv_dt
        cell_work = -constants.c_pd*ke_dissipation_heating(u,v,du,dv,dt)
        cell_heat = constants.c_pd*column_output.dT_dt
        result.update(backend_dry_residual_Wm2=integrate(cell_heat+cell_work)-dry_flux,
                      bridge_residual_Wm2=integrate(heating-cell_heat-cell_work)+edge_work,
                      bridge_roundoff_Wm2=64*np.finfo(np.float64).eps * jnp.maximum(
                          1., integrate(jnp.abs(heating)+jnp.abs(cell_heat)
                                        +jnp.abs(native_work)+jnp.abs(cell_work))),
                      cell_ke_Wm2=integrate(cell_work))
        au,av=reconstruct_cell_velocity(tendency.du_dt.data,mesh)
        result['source_applied_u_Pa']=integrate(au-du)
        result['source_applied_v_Pa']=integrate(av-dv)
    return {key: float(value) for key,value in result.items()}


def captured_call(config, state, mesh, coord, dt, phys_state=None, forcing=None, land=None):
    """Call the actual bridge once; record its unmodified backend output."""
    captured=[]
    original=bridge.get_turbulence_fn
    def record(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            value=fn(*args, **kwargs)
            captured.append(value[0] if isinstance(value, tuple) and not hasattr(value,'du_dt') else value)
            return value
        return wrapped
    def select(cfg):
        name,fn,sub=original(cfg)
        return name, (None if fn is None else record(fn)), sub
    with patch.object(bridge,'get_turbulence_fn',select), patch.object(
            bridge,'_run_icon_turbulence',record(bridge._run_icon_turbulence)):
        fn=bridge.make_turbulence_physics(config,'mpas',dt=dt,f_land=land,
            mynn_initflag=True if config.scheme=='mynn25' else None)
        out,carry=fn(state,mesh,coord,phys_state,forcing)
    assert len(captured)==(0 if config.scheme=='none' else 1)
    return out, (captured[0] if captured else None), carry


def known_answer_control():
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.core.state import HydrostaticTendencies
    from legoesm.grids.vertical import standard_hybrid_levels
    set_policy(PrecisionPolicy.fp64())
    mesh=create_grid('mpas',1)
    coord=standard_hybrid_levels(5)
    state=held_suarez_init_mpas(mesh,coord)
    state=state._replace(u=state.u.replace(data=jnp.zeros_like(state.u.data)),
        p_s=state.p_s.replace(data=85000.+10000.*jnp.cos(mesh.latCell)))
    mass=coord.layer_thickness_dp(state.p_s.data)/constants.g
    flux=2.+jnp.cos(mesh.latCell)
    heat=jnp.broadcast_to(flux[:,None]/jnp.sum(mass,axis=-1)[:,None]/constants.c_pd,mass.shape)
    t=HydrostaticTendencies(du_dt=state.u.replace(data=jnp.zeros_like(state.u.data)),
        dT_dt=state.T.replace(data=heat),
        dp_s_dt=state.p_s.replace(data=jnp.zeros_like(state.p_s.data)),
        dphis_dt=state.phis.replace(data=jnp.zeros_like(state.phis.data)),
        shflx_sfc=state.p_s.replace(data=flux))
    good=budget(state,t,mesh,coord,120.)
    bad=budget(state,t._replace(dT_dt=t.dT_dt.replace(data=heat*2)),mesh,coord,120.)
    assert abs(good['dry_residual_Wm2']) < 64*np.finfo(float).eps*float(area_mean(flux,mesh))
    np.testing.assert_allclose(bad['dry_residual_Wm2'],float(area_mean(flux,mesh)),rtol=1e-14)
    # Single native edge, independent geometry-based KE and momentum answers.
    dt, acceleration = 120., .01
    edge=int(np.argmax(np.abs(np.cos(np.asarray(mesh.angleEdge)))))
    de=jnp.zeros_like(state.u.data).at[edge,:].set(acceleration)
    cells=np.asarray(mesh.cellsOnEdge[:,edge])
    geometry=float(mesh.dcEdge[edge]*mesh.dvEdge[edge])
    total_area=float(jnp.sum(mesh.areaCell))
    adjacent_mass=float(jnp.sum(mass[cells]))
    expected_ke=.25*geometry*adjacent_mass*dt*acceleration**2/total_area
    moving=budget(state,t._replace(du_dt=t.du_dt.replace(data=de)),mesh,coord,dt)
    np.testing.assert_allclose(moving['dry_residual_Wm2'],expected_ke,rtol=1e-14)
    stress={}
    for label, direction in (('u',jnp.cos(mesh.angleEdge[edge])),
                             ('v',jnp.sin(mesh.angleEdge[edge]))):
        expected_momentum=.5*geometry*adjacent_mass*acceleration*float(direction)/total_area
        np.testing.assert_allclose(moving[f'momentum_{label}_Pa'],expected_momentum,rtol=1e-14,atol=1e-15)
        tau=jnp.zeros_like(state.p_s.data).at[cells].set(
            -.5*geometry/mesh.areaCell[cells]*jnp.sum(mass[cells],axis=-1)*acceleration*direction)
        stress['taux_sfc' if label=='u' else 'tauy_sfc']=state.p_s.replace(data=tau)
    impulse=t._replace(du_dt=t.du_dt.replace(data=de),**stress)
    balanced=budget(state,impulse,mesh,coord,dt)
    flipped=budget(state,impulse._replace(taux_sfc=stress['taux_sfc'].replace(
        data=-stress['taux_sfc'].data)),mesh,coord,dt)
    for label in ('u','v'):
        assert abs(balanced[f'momentum_{label}_Pa']) < 64*np.finfo(float).eps
    np.testing.assert_allclose(flipped['momentum_u_Pa'],2*moving['momentum_u_Pa'],rtol=1e-14)
    assert abs(flipped['momentum_u_Pa'])>64*np.finfo(float).eps
    # Nonzero vapour supply and vapour-to-ice phase conversion independently
    # validate the supplementary moist ledger (dry heat alone need not close).
    evap=jnp.full_like(flux,3e-5)
    qv=evap[:,None]/jnp.sum(mass,axis=-1)[:,None]*jnp.ones_like(heat)
    freezing=jnp.full_like(heat,2e-8)
    phase_heat=(_L_V+_L_F)*freezing/constants.c_pd
    moist_t=t._replace(dT_dt=t.dT_dt.replace(data=heat+phase_heat),
        lhflx_sfc=state.p_s.replace(data=_L_V*evap),
        evap_sfc=state.p_s.replace(data=evap),
        tracer_tendencies={'q_v':state.T.replace(data=qv-freezing),
                           'q_i':state.T.replace(data=freezing)})
    moist=budget(state,moist_t,mesh,coord,dt)
    ice_missing=budget(state,moist_t._replace(tracer_tendencies={
        'q_v':state.T.replace(data=qv-freezing)}),mesh,coord,dt)
    expected_ice=float(area_mean(jnp.sum(mass*_L_F*freezing,axis=-1),mesh))
    expected_phase=float(area_mean(jnp.sum(mass*constants.c_pd*phase_heat,axis=-1),mesh))
    assert abs(moist['moist_residual_Wm2'])<64*np.finfo(float).eps*expected_phase
    np.testing.assert_allclose(moist['dry_residual_Wm2'],expected_phase,rtol=1e-14)
    np.testing.assert_allclose(ice_missing['moist_residual_Wm2'],expected_ice,rtol=1e-14)
    assert expected_ice>64*np.finfo(float).eps*expected_phase
    EVIDENCE.mkdir(exist_ok=True)
    (EVIDENCE/'known_answer.json').write_text(json.dumps(dict(good=good,planted=bad,
        impulse=moving,expected_ke_Wm2=expected_ke,balanced=balanced,stress_sign_flip=flipped,
        moist=moist,ice_missing=ice_missing,expected_ice_Wm2=expected_ice),indent=2))


def census_source_files():
    """Actual imported code must belong to this census's resolved worktree."""
    source_files={
        'bridge':bridge.__file__,
        'cell_work':ke_dissipation_heating.__code__.co_filename,
        'reconstruction':reconstruct_cell_velocity.__code__.co_filename,
        'native_ke':kinetic_energy_cell_3d.__code__.co_filename,
    }
    repo=Path(__file__).resolve().parents[2]
    source_files={key:str(Path(value).resolve()) for key,value in source_files.items()}
    assert all(Path(value).is_relative_to(repo) for value in source_files.values()), source_files
    return source_files


def test_known_answer():
    assert os.environ.get('SLURM_JOB_ID'), 'Use sbatch; never run on login'
    known_answer_control()


@pytest.mark.parametrize('scheme',SCHEMES)
def test_checkpoint_probe(scheme):
    assert os.environ.get('SLURM_JOB_ID'), 'Use sbatch'
    assert jax.config.x64_enabled, 'This census requires fp64'
    set_policy(PrecisionPolicy.fp64())
    source_files=census_source_files()
    # Mechanical gate: each census process validates all budget channels first.
    known_answer_control()
    from legoesm.driver.config import experiment_config_from_dict
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.atmosphere.physics._shared import diagnose_grid_w_from_omega
    raw_config=json.loads((RUN/'experiment_config.json').read_text())
    cfg=experiment_config_from_dict(raw_config)
    mesh=create_grid('mpas',cfg.grid.resolution)
    coord=make_cam6_l32_levels()
    # This offline, all-ocean call uses the bridge's own lowest-air-T boundary.
    # No SST/land boundary is archived in these checkpoints. IFS's unresolved
    # terrain variance is explicitly zero in this diagnostic, not inferred.
    land=jnp.zeros(mesh.nCells)
    mesh=mesh._replace(subgrid_topo_filt_stddev=jnp.zeros(mesh.nCells))
    tc=(turbulence_config_for(cfg) if scheme==cfg.turbulence else TurbulenceConfig(scheme=scheme))
    dt=cfg.dycore.dt/cfg.cld_macmic_num_steps
    rows=[]
    for day in DAYS:
        checkpoint=RUN/f'checkpoint_day_{day:04d}.npz'
        with np.load(checkpoint,allow_pickle=False) as data:
            f=lambda name,dims: Field(jnp.asarray(data[name],dtype=jnp.float64),name=name,dims=dims)
            state=HydrostaticState(u=f('u',('nEdges','nlev')),T=f('T',('nCells','nlev')),
                p_s=f('p_s',('nCells',)),phis=f('phis',('nCells',)),
                tracers={str(n):f(f'trc_{n}',('nCells','nlev')) for n in data['tracer_names']})
            np.testing.assert_allclose(data['meta_vgrid'],np.stack([coord.A_half,coord.B_half]),atol=5e-7,rtol=0.)
            forcing={'T_sfc':state.T.data[:,-1]}
            if scheme=='icon_turb':
                forcing['sea_ice_frac']=jnp.zeros(mesh.nCells)
            initial=(bridge.icon_hydrostatic_initial_inputs(tc,state,mesh,coord,dt,
                T_sfc=forcing['T_sfc'],land_frac=land,forcing=forcing) if scheme=='icon_turb' else None)
            ps=init_physics_state(mesh.nCells,coord.n_levels,PhysicsConfig(turbulence=tc),
                                  dtype=jnp.float64,icon_turb_initial=initial)
            # Preserve archived prognostic CLUBB state in the production arm;
            # other schemes cold-start their own carries explicitly.
            if scheme==cfg.turbulence:
                stored={k[len('physstate_'):]:jnp.asarray(data[k],dtype=getattr(ps,k[len('physstate_'):]).dtype)
                    for k in data.files if k.startswith('physstate_') and k[len('physstate_'):] in ps._fields}
                ps=ps._replace(**stored)
            if scheme=='mynn25':
                omega=bridge.mpas_host_omega(state,mesh,coord)
                ps=ps._replace(dyn_w_ls=diagnose_grid_w_from_omega(omega,state.T.data,
                    coord.pressure_at_full(state.p_s.data),state.tracers['q_v'].data))
        out,column,_=captured_call(tc,state,mesh,coord,dt,ps,forcing,land)
        row=budget(state,out,mesh,coord,dt,column)
        assert all(np.isfinite(v) for v in row.values()), row
        output=EVIDENCE/f'{os.environ.get("EDGEKE_PHASE","before")}_{scheme}_{day:04d}.npz'
        arrays=dict(du_dt=np.asarray(out.du_dt.data),dT_dt=np.asarray(out.dT_dt.data),
            taux=np.asarray(out.taux_sfc.data) if out.taux_sfc is not None else np.zeros(mesh.nCells),
            tauy=np.asarray(out.tauy_sfc.data) if out.tauy_sfc is not None else np.zeros(mesh.nCells))
        np.savez(output,**arrays)
        if os.environ.get('EDGEKE_PHASE','before')=='after':
            previous=json.loads((EVIDENCE/f'before_{scheme}.json').read_text())
            assert previous['dt']==dt and previous['scheme_config']==repr(tc)
            assert previous['source_config']==raw_config
            before=next(value for value in previous['rows'] if value['day']==day)
            assert before['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            with np.load(before['tendency_file'],allow_pickle=False) as old:
                # Post-hoc descriptive sizes requested with the before/after
                # tendencies; these are not additional acceptance thresholds.
                for key,unit in (('du_dt','mps2'),('dT_dt','Kps'),('taux','Pa'),('tauy','Pa')):
                    new=arrays[key]
                    assert old[key].shape==new.shape
                    row[f'{key}_before_maxabs_{unit}']=float(np.max(np.abs(old[key])))
                    row[f'{key}_after_maxabs_{unit}']=float(np.max(np.abs(new)))
                    row[f'{key}_delta_maxabs_{unit}']=float(np.max(np.abs(new-old[key])))
            row['heat_delta_Wm2']=row['heat_Wm2']-before['heat_Wm2']
            if column is not None:
                assert abs(row['bridge_residual_Wm2'])<=row['bridge_roundoff_Wm2'],row
            # momentum_[uv]_Pa is descriptive: cell winds rebuilt from edges are a
            # local average. test_native_column_force_audit holds the edge force
            # to the reported stress at round-off.
        rows.append(dict(day=day,checkpoint=str(checkpoint),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            tendency_file=str(output),**row))
    receipt=dict(scheme=scheme,dt=dt,nCells=mesh.nCells,nlev=coord.n_levels,
        phase=os.environ.get('EDGEKE_PHASE','before'),metric_version='native_edge_increment_v2',
        sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','HEAD'])).hexdigest(),
        source_files=source_files,geometry_dtype=str(mesh.areaCell.dtype),
        state_dtype=str(state.T.data.dtype),jax_version=jax.__version__,
        slurm_job=os.environ['SLURM_JOB_ID'],
        scheme_config=repr(tc),source_config=raw_config,
        boundary='all ocean; T_sfc=lowest air T; stationary surface; sigflt=0',
        carry='checkpoint' if scheme==cfg.turbulence else 'scheme cold start',rows=rows)
    (EVIDENCE/f'{receipt["phase"]}_{scheme}.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))


def validate_rescore_input(record, raw_config):
    """Only original unversioned receipts may be replayed as stored-KE v1."""
    assert 'metric_version' not in record, 'receipt is already versioned'
    assert record['source_config']==raw_config, 'rescore configuration differs'


@pytest.mark.parametrize('scheme',SCHEMES)
def test_rescore_saved_tendencies(scheme):
    """Apply one cancellation-safe metric to BOTH immutable raw tendency sets.

    No turbulence rerun or model edits: only the KE arithmetic is replaced.
    Original v1 receipts are retained; all acceptance constants stay unchanged.
    """
    assert os.environ.get('SLURM_JOB_ID'), 'Use sbatch'
    assert jax.config.x64_enabled
    set_policy(PrecisionPolicy.fp64())
    source_files=census_source_files()
    known_answer_control()
    from legoesm.driver.config import experiment_config_from_dict
    raw_config=json.loads((RUN/'experiment_config.json').read_text())
    cfg=experiment_config_from_dict(raw_config)
    mesh=create_grid('mpas',cfg.grid.resolution)
    coord=make_cam6_l32_levels()
    for phase in ('before','after'):
        record=json.loads((EVIDENCE/f'{phase}_{scheme}.json').read_text())
        validate_rescore_input(record,raw_config)
        record['original_measurement_sha']=record['sha']
        record['rescore_sha']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        record['metric_version']='native_edge_increment_v2'
        record['rescore_source_files']=source_files
        for row in record['rows']:
            checkpoint=Path(row['checkpoint'])
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==row['checkpoint_sha256']
            with np.load(checkpoint,allow_pickle=False) as data, np.load(row['tendency_file'],allow_pickle=False) as tendencies:
                ue=jnp.asarray(data['u'],dtype=jnp.float64)
                ps=jnp.asarray(data['p_s'],dtype=jnp.float64)
                de=jnp.asarray(tendencies['du_dt'],dtype=jnp.float64)
                mass=coord.layer_thickness_dp(ps)/constants.g
                edge=float(native_edge_work(ue,de,mass,mesh,record['dt']))
            storage=row['native_ke_Wm2']
            correction=edge-storage
            row['native_ke_storage_Wm2']=storage
            row['storage_minus_edge_Wm2']=storage-edge
            row['native_ke_Wm2']=edge
            for key in ('dry_residual_Wm2','moist_residual_Wm2','bridge_residual_Wm2'):
                if key in row:
                    row[key+'_v1']=row[key]
                    row[key]+=correction
            assert all(np.isfinite(v) for v in (edge,storage,correction))
            if phase=='after' and 'bridge_residual_Wm2' in row:
                assert abs(row['bridge_residual_Wm2'])<=row['bridge_roundoff_Wm2'],row
        (EVIDENCE/f'v2_{phase}_{scheme}.json').write_text(json.dumps(record,indent=2,allow_nan=False))


@pytest.mark.parametrize('scheme',SCHEMES)
def test_native_column_force_audit(scheme):
    """Post-hoc native column-force audit, independent of reported AFTER stress.

    Original BEFORE stress is minus the kernel's integrated cell force. Its
    plain projection AFTER vertical integration is the native forcing target.
    Compare against mass-integrated edge tendencies, not against R P at cells.
    The unchanged 64-epsilon convention sets the new force-statistic bound.
    """
    assert os.environ.get('SLURM_JOB_ID'), 'Use sbatch'
    assert jax.config.x64_enabled
    set_policy(PrecisionPolicy.fp64())
    sources=census_source_files()
    from legoesm.driver.config import experiment_config_from_dict
    raw_config=json.loads((RUN/'experiment_config.json').read_text())
    cfg=experiment_config_from_dict(raw_config)
    mesh=create_grid('mpas',cfg.grid.resolution)
    coord=make_cam6_l32_levels()
    before=json.loads((EVIDENCE/f'before_{scheme}.json').read_text())
    after=json.loads((EVIDENCE/f'after_{scheme}.json').read_text())
    validate_rescore_input(before,raw_config)
    validate_rescore_input(after,raw_config)
    for key in ('dt','scheme_config','boundary','carry','nCells','nlev'):
        assert before[key]==after[key],key
    area=mesh.dcEdge*mesh.dvEdge
    rows=[]
    for b,a in zip(before['rows'],after['rows']):
        assert b['day']==a['day'] and b['checkpoint_sha256']==a['checkpoint_sha256']
        checkpoint=Path(b['checkpoint'])
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==b['checkpoint_sha256']
        with np.load(checkpoint,allow_pickle=False) as data, np.load(b['tendency_file'],allow_pickle=False) as old:
            mass=coord.layer_thickness_dp(jnp.asarray(data['p_s'],dtype=jnp.float64))/constants.g
            mass_edge=cell_to_edge_avg_3d(mass,mesh)
            # Positive force is into the atmosphere; stored stress is surface gain.
            sx=-jnp.asarray(old['taux'],dtype=jnp.float64)
            sy=-jnp.asarray(old['tauy'],dtype=jnp.float64)
        target=cell_vector_to_edge_normal(sx[:,None],sy[:,None],mesh)[:,0]
        wrong_target=cell_vector_to_edge_normal((sx+1.)[:,None],sy[:,None],mesh)[:,0]
        phases={}
        for phase,row in (('before',b),('after',a)):
            with np.load(row['tendency_file'],allow_pickle=False) as raw:
                de=jnp.asarray(raw['du_dt'],dtype=jnp.float64)
            actual=jnp.sum(mass_edge*de,axis=-1)
            residual=actual-target
            scale=jnp.maximum(1.,jnp.max(jnp.sum(mass_edge*jnp.abs(de),axis=-1)+jnp.abs(target)))
            bound=64*np.finfo(np.float64).eps*scale
            result=dict(mean_abs_Pa=jnp.sum(area*jnp.abs(residual))/jnp.sum(area),
                max_abs_Pa=jnp.max(jnp.abs(residual)),roundoff_Pa=bound,
                global_u_Pa=jnp.sum(area*residual*jnp.cos(mesh.angleEdge))/jnp.sum(mesh.areaCell),
                global_v_Pa=jnp.sum(area*residual*jnp.sin(mesh.angleEdge))/jnp.sum(mesh.areaCell))
            result={key:float(value) for key,value in result.items()}
            assert all(np.isfinite(value) for value in result.values())
            if phase=='after':
                assert result['max_abs_Pa']<=result['roundoff_Pa'],result
                # Add a nonzero 1-Pa source violation: never multiply a zero.
                planted=float(jnp.max(jnp.abs(actual-wrong_target)))
                assert planted>result['roundoff_Pa']
                result['planted_source_error_max_Pa']=planted
            phases[phase]=result
        rows.append(dict(day=b['day'],checkpoint_sha256=b['checkpoint_sha256'],**phases))
    receipt=dict(scheme=scheme,metric='native_column_force_posthoc_v1',source_files=sources,
        sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        definition='sum(m_edge*du_edge)-P_plain(sum(m_cell*du_cell))',rows=rows)
    (EVIDENCE/f'native_momentum_{scheme}.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
