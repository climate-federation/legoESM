"""Non-vacuous CPU controls for the registered existing-data diagnostic."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest

from scripts.validate import sfno_round5_controls as r5


def test_spread_weighting_finite_support_zero_and_thresholds():
    m=r5.moments([2.,4.,np.nan],[3.,1.,100.])
    np.testing.assert_allclose(m,[4.,10.,28.])
    np.testing.assert_allclose(r5.spread(m),np.sqrt(.75))
    assert r5.spread(r5.moments([0.,0.],[1.,2.]))==0.
    assert r5.percent(2.,0.) is None
    assert r5.percent(2.,None) is None
    assert r5.percent(.01,2.)<1.
    assert r5.percent(.03,2.)>1.
    assert r5.percent(.001,2.)<.1
    assert r5.percent(.003,2.)>.1
    # Planted wrong weights change a nonconstant signal's measured variance.
    assert abs(r5.spread(m)-r5.spread(r5.moments([2.,4.],[1.,1.])))>.1


def test_log_linear_inverse_and_no_extrapolation_or_nan_bridge():
    p=np.array([100.,200.,400.])
    f=np.array([2.+3.*np.log(p),[1.,2.,np.nan]])
    target=np.array([[80.,150.,300.,450.],[100.,150.,200.,300.]])
    got=r5.interpolate_back(f,p,target)
    np.testing.assert_allclose(got[0,1:3],2.+3.*np.log(target[0,1:3]))
    assert np.isnan(got[0,[0,3]]).all()
    np.testing.assert_allclose(got[1,:3],[1.,1.+np.log(1.5)/np.log(2.),2.])
    assert np.isnan(got[1,3])
    with pytest.raises(ValueError):r5.interpolate_back(f,p[::-1],target)


def test_planted_nonzero_native_vertical_structure_is_lost():
    p=np.geomspace(100.,100000.,13)
    # Nonzero oscillatory native structure between pressure nodes: 13 values
    # do not encode it. A constant-only control would miss this failure.
    native_p=np.sort(np.r_[p,np.sqrt(p[:-1]*p[1:])])
    f=2.+np.sin(np.arange(native_p.size)*np.pi/2.)
    sampled=r5.probe.at_pressure(f[None,:],np.log(native_p[None,:]),p)
    rebuilt=r5.interpolate_back(sampled,p,native_p[None,:])[0]
    assert np.sqrt(np.mean((rebuilt-f)**2))>.5
    # Control amplitude doubles -> the reconstruction residual doubles.
    sampled2=r5.probe.at_pressure((2*f)[None,:],np.log(native_p[None,:]),p)
    rebuilt2=r5.interpolate_back(sampled2,p,native_p[None,:])[0]
    np.testing.assert_allclose(rebuilt2-2*f,2*(rebuilt-f),atol=1e-13)


@pytest.fixture(scope='module')
def horizontal():
    # Reuse the existing remapper's cube geometry fixture helper.
    spec=importlib.util.spec_from_file_location('existing_remap_test',Path(__file__).with_name('test_remap_fv3_duo_pairs_to_gaussian.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    lon,lat=mod._cube_lonlat(12)
    grid,fw=r5.remap.build_remap(lon,lat,10,'quadratic')
    clon,clat=np.deg2rad(lon).reshape(6,12,12),np.deg2rad(lat).reshape(6,12,12)
    from types import SimpleNamespace
    from legoesm.grids.conservative_regrid_cubedsphere import make_latlon_to_cube_weights
    iw=make_latlon_to_cube_weights(grid,SimpleNamespace(grid_shape_2d=clon.shape,grid_lon=clon,grid_lat=clat))
    return clon,clat,grid,fw,iw,mod._solid_body


def test_roundtrip_constant_nonconstant_and_missing_support(horizontal):
    clon,clat,grid,fw,iw,solid_body=horizontal
    const=np.full((clon.size,2),3.5)
    fields={k:const.copy() for k in r5.remap.LEVEL_VARS};fields['ps']=const[:,0]
    # Cartesian-vector path needs a real vector, not two constant components.
    u,v=solid_body(clon,clat,(1.,0.,0.))
    fields['u']=u.ravel()[:,None]*np.ones((1,2))
    fields['v']=v.ravel()[:,None]*np.ones((1,2))
    result=r5.roundtrip(fields,clon,clat,grid,fw,iw)
    np.testing.assert_allclose(result['t'],const,atol=1e-12)
    # A two-pass first-order reconstruction need not meet an arbitrary
    # one-pass accuracy threshold. Prove the vector path beats the actual
    # planted violation: treating geographic components as scalar fields.
    scalar=[]
    for key in ('u','v'):
        f=fields[key].T.reshape((2,)+clon.shape)
        got=r5.remap.remap_scalar(r5.remap.remap_scalar(f,fw),iw)
        scalar.append(got.reshape(2,-1).T)
    vector_error=max(np.max(abs(result[k]-fields[k])) for k in ('u','v'))
    scalar_error=max(np.max(abs(a-fields[k])) for a,k in zip(scalar,('u','v')))
    print('POLAR vector/scalar max errors',vector_error,scalar_error)
    assert vector_error>0.
    assert scalar_error>vector_error
    pattern=(np.sin(np.arange(clon.size)*1.7)+2.)[:,None]*np.ones((1,2))
    fields['t']=pattern
    result=r5.roundtrip(fields,clon,clat,grid,fw,iw)
    assert np.sqrt(np.mean((result['t']-pattern)**2))>.2
    fields['q'][:]=np.nan
    result=r5.roundtrip(fields,clon,clat,grid,fw,iw)
    assert np.isnan(result['q']).all()


def test_label_inventory_detects_true_input_config_candidate(tmp_path):
    import json
    directory=tmp_path/'c192_l64_3h_heat_exact';directory.mkdir()
    for i,(ic,cfg) in enumerate((('nonzerohash','same'),('nonzerohash','same'),('otherhash','same'),('nonzerohash','different'))):
        path=directory/f'{i}.zarr';path.mkdir()
        (path/'zarr.json').write_text(json.dumps(dict(attributes=dict(config=cfg,sample=json.dumps(dict(input_state_sha256_fp64=ic))))))
    got=r5.label_inventory(tmp_path,tmp_path/'inventory.json')
    assert got['n_stores']==4
    assert got['duplicate_input_config_groups']==[[str(directory/'0.zarr'),str(directory/'1.zarr')]]


def test_shared_overlap_pair_equals_existing_factories(horizontal):
    clon,clat,grid,fw,iw,_=horizontal
    from types import SimpleNamespace
    from legoesm.grids.conservative_regrid_cubedsphere import make_cube_latlon_weights
    pair=make_cube_latlon_weights(SimpleNamespace(grid_shape_2d=clon.shape,grid_lon=clon,grid_lat=clat),grid)
    for got,expected in zip(pair,(fw,iw)):
        for a,b in zip(got,expected):np.testing.assert_array_equal(a,b)


def test_repeat_disagreement_detects_nonzero_error_and_refuses_mismatch():
    x=np.arange(12,dtype=np.float32).reshape(2,3,2)
    y=x+1.;y2=y.copy();y2[0,0,1]+=.5
    sums=r5.paired_label_sums(x,y,x.copy(),y2,[1.,2.])
    np.testing.assert_allclose(sums[:,1],[9.,.25,.5])
    assert sums[1,0]==0.
    np.testing.assert_array_equal(r5.paired_label_sums(x,y,x,y,[1.,2.])[1:],0.)
    bad=x.copy();bad[0,0,0]+=.25
    with pytest.raises(ValueError,match='different interface inputs'):
        r5.paired_label_sums(x,y,bad,y2,[1.,2.])
    bad=y2.copy();bad[0,0,0]=np.nan
    with pytest.raises(ValueError,match='different target support'):
        r5.paired_label_sums(x,y,x,bad,[1.,2.])


def test_native_stored_fields_promoted_before_reconstruction():
    from types import SimpleNamespace
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.core.precision import set_policy, PrecisionPolicy
    set_policy(PrecisionPolicy.fp64())
    n=12;m=n+6;ci=slice(3,n+3)
    grid=create_fv3_duo_grid(n)
    lat=np.stack([g['agrid_lat'][ci,ci] for g in grid.ctx_np['gs6']])
    lon=np.stack([g['agrid_lon'][ci,ci] for g in grid.ctx_np['gs6']])
    static=dict(lat_deg=np.rad2deg(lat).ravel(),lon_deg=np.rad2deg(lon).ravel(),
                ptop_pa=np.array(20.),surface_height_m=np.zeros(6*n*n))
    context=r5.native_wind_context(static,n)
    shape=(6,m,m,64)
    arrays=dict(delp=np.full(shape,100.,dtype=np.float32),
        delz=np.full((6,n,n,64),-100.,dtype=np.float32),
        pt=np.full(shape,301.0234,dtype=np.float32),
        q=np.full(shape,2.001e-6,dtype=np.float32),
        w=np.full(shape,.03123,dtype=np.float32),
        u=np.full((6,m,m+1,64),.25,dtype=np.float32),
        v=np.full((6,m+1,m,64),.5,dtype=np.float32))
    ds=SimpleNamespace(**{'state_'+k:SimpleNamespace(values=v) for k,v in arrays.items()})
    fields,dp,pm,pe,ze=r5.native_fields(ds,static,n,context)
    assert all(f.dtype==np.dtype(np.float64) for f in (*fields.values(),dp,pm,pe,ze))
    # Nonzero data: a float32 square actually differs from promoted arithmetic.
    raw=arrays['pt'][0,3,3,0]
    assert float((arrays['pt']**2)[0,3,3,0])!=float(np.float64(raw)**2)
    np.testing.assert_array_equal(fields['t'],arrays['pt'][:,ci,ci].astype(np.float64).reshape(-1,64))
