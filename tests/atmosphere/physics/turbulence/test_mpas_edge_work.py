"""Native MPAS representation must preserve each backend's budgets.

Total backend conservation debt is deliberately not corrected by this test.
The finite-storage scorer is shared with the checkpoint census, whose known
heat-flux answer and planted violation are exercised here too.
"""
import jax
import jax.numpy as jnp
import numpy as np
import json
import pytest
from unittest.mock import patch

from legoesm import constants
from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
from legoesm.atmosphere.physics._shared import diagnose_grid_w_from_omega, ke_dissipation_heating
from legoesm.atmosphere.physics.combined import PhysicsConfig
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.turbulence import integration as bridge
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.factory import create_grid
from legoesm.grids.vertical import make_cam6_l32_levels
from legoesm.grids.topography import SSOFields
from legoesm.grids.voronoi import (
    SSO_PAD_FILL, cell_vector_to_edge_normal, reconstruct_cell_velocity)
from scripts.validate.mpas_turbulence_edge_work import (
    SCHEMES, budget, captured_call, known_answer_control, census_source_files,
    native_edge_work, area_mean, validate_rescore_input,
)


def test_probe_known_answers(tmp_path,monkeypatch):
    # Ordinary CI needs neither the campaign scratch path nor a scheduler ID.
    previous=get_policy()
    monkeypatch.setattr('scripts.validate.mpas_turbulence_edge_work.EVIDENCE',tmp_path)
    try:
        known_answer_control()
    finally:
        set_policy(previous)


def test_probe_rejects_foreign_source(monkeypatch):
    assert census_source_files()
    monkeypatch.setattr(bridge,'__file__','/foreign/checkout/integration.py')
    with pytest.raises(AssertionError,match='foreign/checkout'):
        census_source_files()


def test_rescore_rejects_mismatched_metadata():
    config={'precision':'fp64'}
    record={'source_config':config}
    validate_rescore_input(record,config)
    with pytest.raises(AssertionError,match='already versioned'):
        validate_rescore_input({**record,'metric_version':'native_edge_increment_v2'},config)
    with pytest.raises(AssertionError,match='configuration differs'):
        validate_rescore_input(record,{'precision':'fp32'})


@pytest.fixture(scope='module')
def native():
    previous=get_policy()
    set_policy(PrecisionPolicy.fp64())
    mesh=create_grid('mpas',1)
    mesh=mesh._replace(subgrid_topo_filt_stddev=jnp.zeros(mesh.nCells),
        sso=SSOFields(*(jnp.full(mesh.nCells,fill) for fill in SSO_PAD_FILL)))
    coord=make_cam6_l32_levels()
    s=held_suarez_init_mpas(mesh,coord,perturbation_amplitude=0.)
    ncell,nlev=s.T.data.shape
    ue=7.*jnp.sin(jnp.arange(s.u.data.size).reshape(s.u.data.shape)*.71)+2.
    s=s._replace(u=s.u.replace(data=ue),
        p_s=s.p_s.replace(data=85000.+10000.*jnp.cos(mesh.latCell)),
        tracers={key:s.T.replace(data=jnp.full((ncell,nlev),value),name=key)
                 for key,value in (('q_v',.002),('q_c',0.),('q_i',0.))})
    try:
        yield s,mesh,coord
    finally:
        set_policy(previous)


@pytest.mark.parametrize('scheme',SCHEMES)
def test_native_bridge_preserves_backend_budget(native,scheme):
    s,mesh,coord=native
    dt=75.
    tc=TurbulenceConfig(scheme=scheme)
    land=jnp.zeros(mesh.nCells)
    forcing={'T_sfc':s.T.data[:,-1]}
    if scheme=='icon_turb':
        forcing['sea_ice_frac']=jnp.zeros(mesh.nCells)
    initial=(bridge.icon_hydrostatic_initial_inputs(tc,s,mesh,coord,dt,
        T_sfc=forcing['T_sfc'],land_frac=land,forcing=forcing) if scheme=='icon_turb' else None)
    ps=init_physics_state(mesh.nCells,coord.n_levels,PhysicsConfig(turbulence=tc),
                          dtype=jnp.float64,icon_turb_initial=initial)
    if scheme=='mynn25':
        ps=ps._replace(dyn_w_ls=diagnose_grid_w_from_omega(bridge.mpas_host_omega(s,mesh,coord),
            s.T.data,coord.pressure_at_full(s.p_s.data),s.tracers['q_v'].data))
    out,column,_=captured_call(tc,s,mesh,coord,dt,ps,forcing,land)
    values=budget(s,out,mesh,coord,dt,column)
    assert all(np.isfinite(v) for v in values.values())
    if scheme=='none':
        assert values['dry_residual_Wm2']==0.
        return
    if scheme=='mynn25':
        mass=coord.layer_thickness_dp(s.p_s.data)/constants.g
        direct=native_edge_work(s.u.data,out.du_dt.data,mass,mesh,dt)
        ld=np.longdouble
        old=np.asarray(s.u.data,dtype=ld)
        delta=np.asarray(out.du_dt.data,dtype=ld)
        m=np.asarray(mass,dtype=ld)
        edge_mass=(m[np.asarray(mesh.cellsOnEdge[0])]+m[np.asarray(mesh.cellsOnEdge[1])])/2
        weights=(np.asarray(mesh.dcEdge,dtype=ld)*np.asarray(mesh.dvEdge,dtype=ld))[:,None]*edge_mass
        total_area=np.sum(np.asarray(mesh.areaCell,dtype=ld))
        formal=np.sum(weights*((old+ld(dt)*delta)**2-old**2)/2)/ld(dt)/total_area
        rounded=np.asarray(s.u.data+dt*out.du_dt.data,dtype=ld)
        stored=np.sum(weights*(rounded**2-old**2)/2)/ld(dt)/total_area
        uc,vc=reconstruct_cell_velocity(s.u.data,mesh)
        cell_work=-constants.c_pd*ke_dissipation_heating(uc,vc,column.du_dt,column.dv_dt,dt)
        non_native=area_mean(jnp.sum(mass*(constants.c_pd*(out.dT_dt.data-column.dT_dt)-cell_work),axis=-1),mesh)
        stable_residual=non_native+direct
        old_de=cell_vector_to_edge_normal(column.du_dt,column.dv_dt,mesh)
        old_residual=native_edge_work(s.u.data,old_de,mass,mesh,dt)-area_mean(jnp.sum(mass*cell_work,axis=-1),mesh)
        evidence=dict(stored_difference_Wm2=values['native_ke_storage_Wm2'],edge_product_Wm2=float(direct),
            formal_longdouble_Wm2=float(formal),rounded_longdouble_Wm2=float(stored),
            storage_minus_edge_Wm2=float(values['native_ke_storage_Wm2']-direct),
            stable_bridge_Wm2=float(stable_residual),old_bridge_stable_Wm2=float(old_residual),
            roundoff_bar_Wm2=values['bridge_roundoff_Wm2'])
        print('MYNN_STORAGE_RESOLUTION',json.dumps(evidence))
        assert abs(float(direct)-float(formal))<=values['bridge_roundoff_Wm2']
        assert abs(float(stable_residual))<=values['bridge_roundoff_Wm2']
        assert abs(float(old_residual))>values['bridge_roundoff_Wm2']
    assert abs(values['bridge_residual_Wm2']) <= values['bridge_roundoff_Wm2'], values
    mass=coord.layer_thickness_dp(s.p_s.data)/constants.g
    # Every edge's column force is the average of its two cells' reported stresses.
    edge_mass=.5*(mass[mesh.cellsOnEdge[0]]+mass[mesh.cellsOnEdge[1]])
    force=np.asarray(jnp.sum(edge_mass*out.du_dt.data,axis=-1))
    target=-np.asarray(cell_vector_to_edge_normal(
        out.taux_sfc.data[:,None],out.tauy_sfc.data[:,None],mesh)[:,0])
    scale=max(1.,float(np.max(np.asarray(jnp.sum(edge_mass*jnp.abs(out.du_dt.data),axis=-1)))))
    assert np.max(np.abs(target))>64*np.finfo(float).eps*scale
    assert np.max(np.abs(force-target))<=64*np.finfo(float).eps*scale


def test_mass_neutral_hybrid_and_jit_grad(native):
    s,mesh,coord=native
    dt=75.
    mass=coord.layer_thickness_dp(s.p_s.data)/constants.g
    u,v=reconstruct_cell_velocity(s.u.data,mesh)
    # Nonzero opposing layer impulses: sum(mass*du)=sum(mass*dv)=0.
    impulse=jnp.sin(mesh.latCell)[:,None]*jnp.linspace(-1.,1.,coord.n_levels)[None,:]
    impulse=impulse-jnp.mean(impulse,axis=-1,keepdims=True)
    du,dv=impulse/mass,2.*impulse/mass
    zero=jnp.zeros_like(du)
    surface=jnp.zeros(mesh.nCells)
    kernel_output=TurbulenceOutput(du,dv,ke_dissipation_heating(u,v,du,dv,dt),
                                  zero,zero,zero,surface,surface,surface,surface)
    def kernel(*args,**kwargs):
        return kernel_output
    with patch.object(bridge,'get_turbulence_fn',lambda cfg:('louis',kernel,cfg.louis)):
        fn=bridge.make_turbulence_physics(TurbulenceConfig(scheme='louis'),'mpas',dt=dt)
        out,_=fn(s,mesh,coord)
        compiled,_=jax.jit(lambda state:fn(state,mesh,coord))(s)
    # Reuse the production adjoint's mass projection, not a second formula.
    expected=cell_vector_to_edge_normal(du,dv,mesh,dp_cell=mass)
    np.testing.assert_allclose(out.du_dt.data,expected,rtol=1e-14,atol=1e-15)
    edge_mass=.5*(mass[mesh.cellsOnEdge[0]]+mass[mesh.cellsOnEdge[1]])
    assert np.max(np.abs(np.sum(np.asarray(edge_mass*out.du_dt.data),axis=-1)))<64*np.finfo(float).eps
    values=budget(s,out,mesh,coord,dt,kernel_output)
    assert abs(values['dry_residual_Wm2'])<=values['bridge_roundoff_Wm2']
    for field in ('du_dt','dT_dt'):
        np.testing.assert_allclose(getattr(out,field).data,getattr(compiled,field).data,rtol=1e-12,atol=1e-15)
    # Differentiate live wind-dependent physics. Fixed manufactured impulses
    # make the native-minus-cell correction independent of the old wind.
    live=bridge.make_turbulence_physics(TurbulenceConfig(scheme='louis'),'mpas',dt=dt)
    grad=jax.grad(lambda ue:jnp.sum(live(s._replace(u=s.u.replace(data=ue)),mesh,coord)[0].dT_dt.data))(s.u.data)
    assert np.all(np.isfinite(grad)) and np.any(np.asarray(grad)!=0.)
