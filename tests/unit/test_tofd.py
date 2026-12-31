"""CAM oracle, RULE 0/5, data identity and MPAS TOFD integration controls."""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import get_policy, set_policy, PrecisionPolicy
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
from legoesm.grids.voronoi import create_voronoi_mesh, reconstruct_cell_velocity
from legoesm.grids.vertical import standard_hybrid_levels
from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
from legoesm.atmosphere.physics.tofd import (
    TOFDParameters, TOFD_DIAGNOSTICS, beljaars_drag, tofd_column_step, make_tofd_physics,
)
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics


@pytest.fixture(autouse=True)
def fp64():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(previous)


def fixture_columns():
    i = np.arange(1, 4)[:, None]
    k = np.arange(1, 5)[None, :]
    return (jnp.asarray(i + 2*k, dtype=jnp.float64),
            jnp.asarray((-1.)**k*i), jnp.asarray(50.*k*k+i), jnp.asarray(50.*i[:, 0]))


def numpy_cam(u, v, z, h):
    # Independent translation of actual CAM beljaars_drag.F90:102-127.
    a1 = np.asarray(h)[:, None]**2 / (.00102 * .00035**-1.9)
    a2 = a1 * .003**(-1.9 - (-2.8))
    zz = np.asarray(z)/1500.
    return -12.*1.*.005*(.6*5)*np.hypot(u, v)*2.109*np.exp(-zz*np.sqrt(zz))*np.asarray(z)**-1.2*a2


def test_hard_limit_cam_and_planted_factor_sign():
    u, v, z, h = fixture_columns()
    expected = numpy_cam(u, v, z, h)
    got = beljaars_drag(u, v, z, h, TOFDParameters(wind_width_ms=0.))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
    for wrong in (got/5, -got):
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(wrong, expected, rtol=1e-12, atol=1e-15)


def test_default_per_fixture_gap():
    u, v, z, h = fixture_columns()
    hard, smooth = numpy_cam(u, v, z, h), np.asarray(beljaars_drag(u, v, z, h))
    gap = np.max(np.abs(smooth-hard), axis=1)
    # Slurm 29171614 measured per-column maximum rate discrepancy [s^-1].
    print('RULE5_RATE_GAPS', gap.tolist())
    recorded = np.array([1.9005612801565675e-08, 5.251469587525394e-08, 8.856313448465762e-08])
    np.testing.assert_allclose(gap, recorded, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize('wind', [0., .01, 5.])
def test_default_gradients(wind):
    z, h = jnp.array([[60., 200.]]), jnp.array([100.])
    def fn(x):
        du, dv, heat, _ = tofd_column_step(x, x*.3, z, h, 1800.)
        return jnp.sum(du + dv + heat)
    x = jnp.full((1, 2), wind, dtype=jnp.float64)
    check_grads(fn, (x,), order=1, modes=['fwd', 'rev'], atol=1e-6, rtol=1e-6)
    grad = jax.grad(fn)(x)
    assert np.all(np.isfinite(grad)) and np.any(np.asarray(grad) != 0)


def roundoff(lhs, rhs):
    lhs, rhs = np.asarray(lhs), np.asarray(rhs)
    scale = max(1., float(np.sum(np.abs(lhs))+np.sum(np.abs(rhs))))
    assert abs(float(np.sum(lhs)-np.sum(rhs))) <= 64*np.finfo(np.float64).eps*scale


def test_column_budget_and_missing_heat_control():
    u, v, z, h = fixture_columns()
    dt = 1800.
    mass = jnp.array([[1., 20., 30., 400.], [5., 6., 70., 800.], [2., 15., 200., 900.]])
    du, dv, heat, drag = tofd_column_step(u, v, z, h, dt)
    loss = -mass*(du*(u+.5*dt*du) + dv*(v+.5*dt*dv))
    roundoff(mass*constants.c_pd*heat, loss)
    with pytest.raises(AssertionError):
        roundoff(jnp.zeros_like(loss), loss)
    np.testing.assert_allclose(u+dt*du, u/(1-dt*drag), rtol=1e-14)
    np.testing.assert_allclose(v+dt*dv, v/(1-dt*drag), rtol=1e-14)
    for arr in tofd_column_step(u, v, z, jnp.zeros_like(h), dt):
        assert np.all(np.asarray(arr) == 0)
    for arr in tofd_column_step(jnp.zeros_like(u), jnp.zeros_like(v), z, h, dt)[:3]:
        assert np.all(np.asarray(arr) == 0)


@pytest.fixture
def native():
    mesh = create_voronoi_mesh(1, lloyd_iterations=5)
    mesh = mesh._replace(tofd_sgh30=40.+120.*jnp.cos(mesh.latCell)**2)
    sig = standard_hybrid_levels(5)
    s = held_suarez_init_mpas(mesh, sig, seed=42)
    s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), s)
    shape = s.u.data.shape
    s = s._replace(u=s.u.replace(data=7.*jnp.sin(jnp.arange(np.prod(shape)).reshape(shape)*.71)+2.),
                   p_s=s.p_s.replace(data=85000.+10000.*jnp.cos(mesh.latCell)))
    return mesh, sig, s


def test_native_budget_jit_and_planted_failures(native):
    mesh, sig, s = native
    dt = 1800.
    fn = make_tofd_physics(dt)
    t = fn(s, mesh, sig)
    assert t.du_dt.units == "m/s^2" and t.dT_dt.units == "K/s"
    assert t.dp_s_dt.units == "Pa/s" and t.dphis_dt.units == "m^2/s^3"
    tj = jax.jit(fn)(s, mesh, sig)
    np.testing.assert_allclose(t.du_dt.data, tj.du_dt.data, rtol=1e-12, atol=1e-15)
    mass = jnp.diff(sig.pressure_at_half(s.p_s.data), axis=-1)/constants.g
    weight = mesh.areaCell[:, None]*mass
    loss = weight*(kinetic_energy_cell_3d(s.u.data, mesh)
                   - kinetic_energy_cell_3d(s.u.data+dt*t.du_dt.data, mesh))/dt
    heat = weight*constants.c_pd*t.dT_dt.data
    roundoff(heat, loss)
    print('NATIVE_TOFD_BUDGET_W', json.dumps({
        'heat': float(jnp.sum(heat)), 'ke_loss': float(jnp.sum(loss)),
        'residual': float(jnp.sum(heat)-jnp.sum(loss)),
        'roundoff_bar': 64*np.finfo(np.float64).eps*max(1., float(jnp.sum(jnp.abs(heat))+jnp.sum(jnp.abs(loss)))),
    }))
    assert float(jnp.sum(heat)) > 0
    with pytest.raises(AssertionError):
        roundoff(jnp.zeros_like(heat), loss)
    with pytest.raises(AssertionError):
        duplicated_loss = weight*(kinetic_energy_cell_3d(s.u.data, mesh)
            - kinetic_energy_cell_3d(s.u.data+2*dt*t.du_dt.data, mesh))/dt
        roundoff(heat, duplicated_loss)
    # Independent finite storage change, rather than reusing R(tendency).
    old_u,old_v=reconstruct_cell_velocity(s.u.data,mesh)
    new_u,new_v=reconstruct_cell_velocity(s.u.data+dt*t.du_dt.data,mesh)
    for old,new,stress in ((old_u,new_u,t.tauu_tofd.data),(old_v,new_v,t.tauv_tofd.data)):
        for cell in range(mesh.nCells):
            roundoff(mass[cell]*(new[cell]-old[cell])/dt,-stress[cell])
    au, av = reconstruct_cell_velocity(t.du_dt.data, mesh)
    for a, stress in ((au, t.tauu_tofd.data), (av, t.tauv_tofd.data)):
        np.testing.assert_allclose(stress, -jnp.sum(mass*a, axis=-1), rtol=1e-12, atol=1e-15)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(-stress, -jnp.sum(mass*a, axis=-1), rtol=1e-12, atol=1e-15)
    # Projection residual is explicitly routed into heat, not discarded.
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
    u,v = reconstruct_cell_velocity(s.u.data,mesh)
    z,_ = compute_heights_from_sigma(s.T.data,sig.pressure_at_half(s.p_s.data))
    _,_,isolated,_ = tofd_column_step(u,v,z,mesh.tofd_sgh30,dt)
    with pytest.raises(AssertionError):
        roundoff(weight*constants.c_pd*isolated, loss)
    # Native allocation differentiates through reconstruction and finite KE work.
    check_grads(lambda x: jnp.sum(fn(s._replace(u=s.u.replace(data=x)), mesh, sig).dT_dt.data),
                (s.u.data,), order=1, modes=['fwd','rev'], rtol=1e-5, atol=1e-5)


def bare_config():
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    return PhysicsConfig(radiation=RadiationConfig(scheme='none'),
        convection=ConvectionConfig(scheme='none'), turbulence=TurbulenceConfig(scheme='none'),
        microphysics=MicrophysicsConfig(scheme='none'))


def advance(s, t, dt):
    tr = s.tracers
    if tr and t.tracer_tendencies:
        tr = {k: f.replace(data=f.data+dt*t.tracer_tendencies[k].data)
              if k in t.tracer_tendencies else f for k,f in tr.items()}
    return s._replace(u=s.u.replace(data=s.u.data+dt*t.du_dt.data),
                      T=s.T.replace(data=s.T.data+dt*t.dT_dt.data),
                      p_s=s.p_s.replace(data=s.p_s.data+dt*t.dp_s_dt.data), tracers=tr)


@pytest.mark.parametrize('n', [1, 2])
def test_combined_post_macmic_and_diagnostics(native,n):
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    mesh,sig,s = native
    cfg = bare_config()._replace(turbulence=TurbulenceConfig(scheme='tke'))
    dt = 120.
    # Completed baseline macmic tendency, then isolated TOFD on its updated state.
    base = make_physics(cfg, model_type='mpas', dt=dt, cld_macmic_num_steps=n,
                        surface_bulk_coeffs=None)(s,mesh,sig)
    if type(base) is tuple: base=base[0]
    expect = make_tofd_physics(dt)(advance(s,base,dt),mesh,sig)
    fn = make_physics(cfg._replace(tofd_beljaars=True),model_type='mpas',dt=dt,
                      cld_macmic_num_steps=n,surface_bulk_coeffs=None)
    got = fn(s,mesh,sig)
    if type(got) is tuple: got=got[0]
    for key in ('du_dt','dT_dt'):
        np.testing.assert_allclose(getattr(got,key).data,
            getattr(base,key).data+getattr(expect,key).data,rtol=1e-12,atol=1e-15)
    for key in TOFD_DIAGNOSTICS:
        assert getattr(got,key) is not None
    off = make_physics(cfg._replace(tofd_beljaars=False),model_type='mpas',dt=dt,
                      cld_macmic_num_steps=n,surface_bulk_coeffs=None)(s,mesh,sig)
    if type(off) is tuple: off=off[0]
    for a,b in zip(jax.tree_util.tree_leaves(base),jax.tree_util.tree_leaves(off)):
        assert np.array_equal(a,b)


def test_data_asset_and_mismatch_controls(native,tmp_path,monkeypatch):
    from legoesm.grids.topography import load_tofd_sgh30, tofd_mesh_sha256
    import xarray as xr
    mesh,_,_ = native
    ds=xr.Dataset({'SGH30':(('nCells',),np.asarray(mesh.tofd_sgh30),{'units':'m'}),
                   'cell_id':(('nCells',),np.arange(mesh.nCells)),
                   'latCell':(('nCells',),np.asarray(mesh.latCell)),
                   'lonCell':(('nCells',),np.asarray(mesh.lonCell))},
                  attrs={'mesh_sha256':tofd_mesh_sha256(mesh),
                         'remap_method':'periodic_polar_bilinear_on_variance'})
    p=tmp_path/'sgh.nc'
    def save(d):
        d.to_netcdf(p)
        return hashlib.sha256(p.read_bytes()).hexdigest()
    sha=save(ds)
    # Exercise asset-only distribution through the real CLI entry point and
    # loader, with synthetic pins/mesh; no forecast inputs or network needed.
    from scripts.validate.atmosphere import tofd_offline as probe
    source=tmp_path/'source.nc'
    xr.Dataset({'SGH30': (('lat','lon'), np.ones((2,2)), {'units':'m'})},
               coords={'lat': [-45.,45.], 'lon': [0.,180.]}).to_netcdf(source)
    source_bytes=source.read_bytes()
    monkeypatch.setattr(probe, '_SOURCE_SHA256', hashlib.sha256(source.read_bytes()).hexdigest(), raising=False)
    monkeypatch.setattr(probe, '_ASSET_SHA256', sha, raising=False)
    monkeypatch.setattr(probe, 'create_voronoi_mesh', lambda *a, **k: mesh)
    asset=tmp_path/f'sgh30_cam_a03b84b7c4_{tofd_mesh_sha256(mesh)}_bilinear_variance.nc'
    asset.write_bytes(p.read_bytes())
    sidecar=asset.with_suffix('.nc.sha256')
    sidecar.write_text(sha+'  '+asset.name+'\n')
    monkeypatch.setenv('SLURM_JOB_ID','synthetic-test')
    monkeypatch.setattr('sys.argv',['tofd_offline','--asset-only',
        '--source-file',str(source),'--asset-dir',str(tmp_path)])
    probe.main()
    receipt=json.loads(asset.with_suffix('.nc.staging.json').read_text())
    assert receipt['sha256']==sha and receipt['mesh_sha256']==tofd_mesh_sha256(mesh)
    assert receipt['source_sha256']==probe._SOURCE_SHA256
    assert receipt['mesh_recipe']['precision']=='fp64'
    source.write_bytes(b'planted source replacement')
    with pytest.raises(ValueError,match='source checksum'):
        probe.main()
    source.write_bytes(source_bytes)
    # Even a new self-consistent sidecar cannot redefine the approved asset.
    changed=ds.copy(deep=True)
    changed['SGH30']=changed.SGH30+1.
    changed.SGH30.attrs['units']='m'
    changed.to_netcdf(asset)
    sidecar.write_text(hashlib.sha256(asset.read_bytes()).hexdigest()+'  '+asset.name+'\n')
    with pytest.raises(ValueError,match='canonical SGH30 asset checksum'):
        probe.main()
    np.testing.assert_array_equal(load_tofd_sgh30(mesh,str(p),sha),mesh.tofd_sgh30)
    from legoesm.driver.config import ExperimentConfig,GridConfig,DycoreConfig
    cfg=ExperimentConfig(grid=GridConfig(grid_type='mpas',resolution=1),
                         dycore=DycoreConfig(discretization='mpas'),
                         tofd_beljaars=True,tofd_sgh30_path=str(p),tofd_sgh30_sha256=sha)
    cfg.validate_strict()
    with pytest.raises(ValueError,match='checksum'):
        cfg._replace(tofd_sgh30_sha256='0'*64).validate_strict()
    with pytest.raises(ValueError,match='tofd_sgh30_path'):
        cfg._replace(tofd_sgh30_path='').validate_strict()
    missing=ds.drop_vars('SGH30')
    with pytest.raises(ValueError,match='missing SGH30'):
        cfg._replace(tofd_sgh30_sha256=save(missing)).validate_strict()
    sha=save(ds)

    with pytest.raises(ValueError,match='checksum'): load_tofd_sgh30(mesh,str(p),'0'*64)
    wrong=mesh._replace(latCell=mesh.latCell.at[1].add(.01))
    with pytest.raises(ValueError,match='mesh checksum'): load_tofd_sgh30(wrong,str(p),sha)
    ds['cell_id']=(('nCells',),np.roll(np.arange(mesh.nCells),1))
    with pytest.raises(ValueError,match='IDs'): load_tofd_sgh30(mesh,str(p),save(ds))
    ds['cell_id']=(('nCells',),np.arange(mesh.nCells))
    ds.attrs['remap_method']='nearest'
    with pytest.raises(ValueError,match='unknown'): load_tofd_sgh30(mesh,str(p),save(ds))


def test_variance_remap_poles_seam_and_transpose():
    from legoesm.grids.topography import _regrid_to_target
    lat=np.array([-89.,0.,89.]);lon=np.array([0.,120.,240.])
    h=np.array([[2.,4.,8.]]*3)
    y=np.array([-90.,90.,0.,0.]);x=np.array([0.,0.,359.9,-.1])
    for value in (0.,7.):
        np.testing.assert_allclose(_regrid_to_target(lat,lon,np.full((3,3),value**2),y,x),value**2)
    a=_regrid_to_target(lat,lon,h*h,y,x)
    assert a[0]==4 and a[1]==4 and abs(a[2]-a[3]) < 1e-12
    assert np.sqrt(a[2]) != _regrid_to_target(lat,lon,h,y,x)[2]
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(a,_regrid_to_target(lat,lon,(h*h).T,y,x),rtol=1e-12,atol=1e-15)


def test_config_roundtrip_refusals_and_cli():
    from legoesm.driver.config import (ExperimentConfig,
        experiment_config_to_dict,experiment_config_from_dict)
    cfg=ExperimentConfig(tofd_beljaars=True,tofd_sgh30_path='/missing',tofd_sgh30_sha256='0'*64,
                         tofd=TOFDParameters(wind_width_ms=.02))
    clone=experiment_config_from_dict(json.loads(json.dumps(experiment_config_to_dict(cfg))),strict=True)
    assert clone.tofd==cfg.tofd and clone.tofd_beljaars
    assert ExperimentConfig.from_amip_config(cfg.to_amip_config()).tofd==cfg.tofd
    with pytest.raises(ValueError,match='tofd'): cfg.validate_strict()
    with pytest.raises(ValueError,match='MPAS'):
        make_physics(bare_config()._replace(tofd_beljaars=True),model_type='hydrostatic')
    with pytest.raises(ValueError,match='Unknown model_type'):
        make_physics(bare_config(),model_type='bad')
    source=Path('scripts/run/run_amip.py').read_text()
    assert '"--tofd-beljaars", action=argparse.BooleanOptionalAction' in source
    assert 'tofd_beljaars=args.tofd_beljaars' in source
    assert '"tofd_sgh30_path"' in source
    from scripts.run.run_amip import build_arg_parser,build_config_from_args
    from legoesm.driver.run_config_yaml import load_yaml_config
    parser=build_arg_parser()
    production=load_yaml_config('config/amip/amip_production.yaml',parser)
    assert production['tofd_beljaars'] is False
    options=load_yaml_config('config/amip/amip_tofd_beljaars.yaml',parser)
    parser.set_defaults(**options)
    args=parser.parse_args(['--tofd-wind-width-ms','0.02'])
    resolved=build_config_from_args(args)
    assert resolved.tofd_beljaars and resolved.tofd.wind_width_ms==.02
    assert resolved.tofd_sgh30_path==args.tofd_sgh30_file
    assert resolved.tofd_sgh30_sha256==args.tofd_sgh30_sha256
    assert not parser.parse_args(['--no-tofd-beljaars']).tofd_beljaars
    with pytest.raises(ValueError,match='bool'):
        make_physics(bare_config()._replace(tofd_beljaars='bad'),model_type='mpas')



def test_missing_mesh_data_fails(native):
    mesh,sig,s=native
    with pytest.raises(ValueError,match='SGH30'):
        make_tofd_physics(1800.)(s,mesh._replace(tofd_sgh30=None),sig)


def test_offline_probe_guard_and_builder_rejects_wrong_source(tmp_path,monkeypatch):
    from scripts.validate.atmosphere.tofd_offline import main
    from legoesm.grids.topography import build_tofd_sgh30_asset
    monkeypatch.delenv('SLURM_JOB_ID',raising=False)
    monkeypatch.setattr('sys.argv',['tofd_offline','--evidence-dir',str(tmp_path),
                                    '--run-dir',str(tmp_path),'--asset-dir',str(tmp_path)])
    with pytest.raises(RuntimeError,match='sbatch'): main()
    source=tmp_path/'wrong.nc';source.write_bytes(b'planted invalid source')
    with pytest.raises(ValueError,match='source checksum'):
        build_tofd_sgh30_asset(None,source,tmp_path/'unused.nc')


def test_off_matches_production_head_bitwise(native):
    import subprocess,types,sys
    name='tofd_parent_combined_reference'
    parent=types.ModuleType(name)
    sys.modules[name]=parent
    source=subprocess.check_output(['git','show','9d3f5f8039e326289b2db97202524d1ab51615e5:packages/atmosphere/legoesm/atmosphere/physics/combined.py'],text=True)
    # the ledger module moved to core after that commit (#2957)
    source=source.replace('legoesm.diagnostics.process_ledger','legoesm.core.process_ledger')
    exec(compile(source,'production_parent_combined.py','exec'),parent.__dict__)
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    cfg=bare_config()._replace(turbulence=TurbulenceConfig(scheme='tke'))
    mesh,sig,s=native
    for n in (1,2):
        before=parent.make_physics(cfg,model_type='mpas',dt=120.,cld_macmic_num_steps=n,
                                  surface_bulk_coeffs=None)(s,mesh,sig)
        after=make_physics(cfg,model_type='mpas',dt=120.,cld_macmic_num_steps=n,
                          surface_bulk_coeffs=None)(s,mesh,sig)
        left,right=jax.tree_util.tree_leaves(before),jax.tree_util.tree_leaves(after)
        assert len(left)==len(right)
        for a,b in zip(left,right): np.testing.assert_array_equal(a,b)


def test_tofd_cadence_applied_once(native):
    from legoesm.atmosphere.physics.combined import held_physics_variant,physics_cache_seed
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    mesh,sig,s=native
    cfg=bare_config()._replace(tofd_beljaars=True)
    fn=make_physics(cfg,model_type='mpas',dt=1800.,physics_cadence='write',physics_cadence_steps=16,
                    surface_bulk_coeffs=None)
    ps=init_physics_state(mesh.nCells,s.T.data.shape[1],cfg)
    ps=ps._replace(held_physics=physics_cache_seed(fn,s,mesh,sig,ps))
    t,ps1=fn(s,mesh,sig,phys_state=ps)
    direct=make_tofd_physics(1800.)(s,mesh,sig)
    # Cache write scales tendencies so host DT=1800/16 applies the full increment.
    np.testing.assert_allclose(t.du_dt.data/16,direct.du_dt.data,rtol=1e-12,atol=1e-15)
    held,_=held_physics_variant(fn)(s,mesh,sig,phys_state=ps1)
    assert np.all(np.asarray(held.du_dt.data)==0)
    assert np.all(np.asarray(held.dT_dt.data)==0)
    np.testing.assert_array_equal(held.tauu_tofd.data,t.tauu_tofd.data)


@pytest.mark.parametrize('n',[1,2])
@pytest.mark.parametrize('held',[False,True])
def test_order_radiation_gwd_and_radiation_cache(native,monkeypatch,n,held):
    import legoesm.atmosphere.physics.combined as combined
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.gravity_wave_drag import GravityWaveDragConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.core.state import HydrostaticTendencies
    mesh,sig,s=native
    dt=120.
    seen={}
    def tendency(st,du=0.,heat=0.):
        return HydrostaticTendencies(du_dt=st.u.replace(data=jnp.zeros_like(st.u.data)+du),
            dT_dt=st.T.replace(data=jnp.zeros_like(st.T.data)+heat),
            dp_s_dt=st.p_s.replace(data=jnp.zeros_like(st.p_s.data)),
            dphis_dt=st.phis.replace(data=jnp.zeros_like(st.phis.data)))
    def turb_factory(*a,**k):
        def fn(st,grid,sc,phys_state=None): return tendency(st,du=-.001),None
        return fn
    def rad_factory(*a,**k):
        def fn(st,grid,sc):
            seen['rad']=st
            return tendency(st,heat=.002)
        return fn
    def gwd_factory(*a,**k):
        def fn(st,grid,sc,phys_state=None):
            seen['gwd']=st
            return tendency(st),None
        return fn
    monkeypatch.setattr(combined,'make_turbulence_physics',turb_factory)
    monkeypatch.setattr(combined,'make_radiation_physics',rad_factory)
    monkeypatch.setattr(combined,'make_gwd_physics',gwd_factory)
    cfg=bare_config()._replace(tofd_beljaars=True,radiation=RadiationConfig(scheme='gray'),
        gravity_wave_drag=GravityWaveDragConfig(scheme='rayleigh'),turbulence=TurbulenceConfig(scheme='louis'),
        module_checkpoint=False)  # the spies read concrete module inputs
    ps=init_physics_state(mesh.nCells,s.T.data.shape[1],cfg)
    ps=ps._replace(rad_heating=jnp.full(s.T.data.shape,.002))
    fn=make_physics(cfg,model_type='mpas',dt=dt,need_rad=not held,cld_macmic_num_steps=n,
                    surface_bulk_coeffs=None)
    got,pout=fn(s,mesh,sig,phys_state=ps)
    post_mac=s._replace(u=s.u.replace(data=s.u.data-dt*.001))
    extra=make_tofd_physics(dt)(post_mac,mesh,sig)
    post_tofd=advance(post_mac,extra,dt)
    if not held:
        np.testing.assert_allclose(seen['rad'].u.data,post_tofd.u.data,rtol=1e-12,atol=1e-15)
        np.testing.assert_allclose(seen['rad'].T.data,post_tofd.T.data,rtol=1e-12,atol=1e-15)
        np.testing.assert_array_equal(pout.rad_heating,jnp.full(s.T.data.shape,.002))
    else: assert 'rad' not in seen
    np.testing.assert_allclose(seen['gwd'].T.data,post_tofd.T.data+dt*.002,rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(got.du_dt.data,-.001+extra.du_dt.data,rtol=1e-12,atol=1e-15)


def test_refuses_incompatible_split_and_antidrag():
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.tofd import validate_tofd_parameters
    cfg=bare_config()._replace(tofd_beljaars=True,microphysics=MicrophysicsConfig(scheme='ifs_cloudsc'))
    with pytest.raises(ValueError,match='ifs_cloudsc'):
        make_physics(cfg,model_type='mpas')
    for key in ('alpha','beta','cmd','ccorr','fit','wind_width_ms','ih','kflt','k1','height_scale_m'):
        with pytest.raises(ValueError,match='tofd'):
            validate_tofd_parameters(TOFDParameters()._replace(**{key:-1.}))


def test_driver_global_asset_then_local_ids(native,monkeypatch):
    from types import SimpleNamespace
    from legoesm.driver.model_driver import ModelDriver
    import legoesm.grids.topography as topo
    mesh,_,_=native
    ids=np.array([3,1,2])
    layout=SimpleNamespace(partition=SimpleNamespace(local_cells=ids),local_mesh=mesh)
    class Layout(SimpleNamespace):
        def _replace(self,**kw): return Layout(**{**self.__dict__,**kw})
    layout=Layout(**layout.__dict__)
    d=ModelDriver.__new__(ModelDriver)
    d._grid_global=mesh;d.grid=mesh;d._voronoi_layout=layout
    d.config=SimpleNamespace(tofd_sgh30_path='pinned',tofd_sgh30_sha256='hash')
    observed=[]
    def load(target,path,sha):
        assert target is mesh and path=='pinned' and sha=='hash'
        observed.append(True)
        return jnp.arange(mesh.nCells,dtype=jnp.float64)
    monkeypatch.setattr(topo,'load_tofd_sgh30',load)
    d._attach_tofd_sgh30()
    np.testing.assert_array_equal(d.grid.tofd_sgh30,ids)
    np.testing.assert_array_equal(d._voronoi_layout.local_mesh.tofd_sgh30,ids)
    assert observed==[True]


def test_budget_plot_uses_receipt_and_refuses_missing_data():
    from scripts.plot.plot_tofd_budget import plot_budget
    import matplotlib.pyplot as plt
    record={'heat': 3., 'ke_loss': 3.125, 'residual': -.125, 'roundoff_bar': .01}
    fig=plot_budget('NATIVE_TOFD_BUDGET_W '+json.dumps(record))
    np.testing.assert_array_equal([p.get_height() for p in fig.axes[0].patches], [3.125,3.])
    np.testing.assert_array_equal(fig.axes[1].collections[0].get_offsets(), [[0.,-.125]])
    plt.close(fig)
    for bad in ('', 'NATIVE_TOFD_BUDGET_W '+json.dumps({**record, 'heat': float('nan')})):
        with pytest.raises(ValueError):
            plot_budget(bad)
