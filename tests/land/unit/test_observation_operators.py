"""Known answers of the observation operators (needs JAX_ENABLE_X64=1)."""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land import observation_operators as op
from legoesm.land.carbon.config import CarbonState
from legoesm.land.state import MultiLayerLandState

RTOL = ATOL = 1e-12


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


def carbon(scale=1.):
    return CarbonState(*(jnp.asarray([v * scale]) for v in (1., 2., 4., 8., 16., 32., 64., 128.)))


def test_a_cell_next_to_a_column_has_no_weight_in_it():
    """The model's coordinates are off by a rounding error, more often on a graphics card; every cell still lies in one column."""
    lat, lon = np.arange(720) * .25 - 89.875, np.arange(1440) * .25 + .125
    rng = np.random.default_rng(0)
    off = lambda x: x + 1e-14 * rng.choice([-1, 1], len(x))  # noqa: E731
    w = op.spatial_weights(lat, lon, off(np.arange(-89., 90., 2.)), off(np.arange(0., 360., 2.)))
    np.testing.assert_array_equal(np.bincount(np.asarray(w.src_indices)[np.asarray(w.weights) > 0], minlength=720 * 1440), 1)
    np.testing.assert_allclose(np.asarray(w.weights).sum(-1), 1., rtol=1e-12)


def test_spatial_area_mask_quality_and_gradient():
    # Whole two-row sphere: each target's latitude halves have unequal areas.
    w = op.spatial_weights([-67.5, -22.5, 22.5, 67.5], [0, 90, 180, 270],
                           [-45, 45], [45, 225])
    x = jnp.array([2., 4., 8., 16., 10., 14., 20., 24.,
                   30., 34., 40., 44., 50., 54., 60., 64.])
    b = np.sqrt(.5)
    expected = [(1-b)*3+b*12, (1-b)*12+b*22,
                b*32+(1-b)*52, b*42+(1-b)*62]
    f = lambda a: op.aggregate_observations(a, w, jnp.ones(16), min_coverage=.5)
    close(f(x).value, expected)
    close(jax.jit(f)(x).value, expected)
    grad = jax.grad(lambda a: f(a).value[0])(x)
    close(grad[:8], [(1-b)/2, (1-b)/2, 0, 0, b/2, b/2, 0, 0])
    # Remove the larger-area row: no longer >=50% coverage.
    z = x.at[4:8].set(jnp.nan)
    assert not np.asarray(f(z).valid)[:2].any()
    assert np.isnan(np.asarray(f(z).value)[:2]).all()
    # Eligible-land denominator, partial and all missing, independent quality.
    eligible = jnp.array([1., 1., 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    q = jnp.ones(16).at[0].set(3).at[1].set(1)
    partial = op.aggregate_observations(x.at[1].set(jnp.nan), w, eligible,
                                      min_coverage=.5, quality=q)
    close(partial.value[0], 2.)
    close(partial.coverage[0], .5)
    close(partial.weight[0], 3.)
    assert not bool(partial.valid[1]) and np.isnan(partial.value[1])
    mixed = op.aggregate_observations(x, w, eligible, min_coverage=.5, quality=q)
    close(mixed.value[0], 3.)  # quality does not bias the area mean
    close(mixed.weight[0], 2.)
    missing = jax.grad(lambda a: jnp.sum(jnp.where(f(a).valid, f(a).value, 0)))(z)
    assert np.isfinite(missing).all()
    # Periodic seam: target centred at zero overlaps both +/-45-degree cells.
    seam = op.spatial_weights([-45,45], [-135,-45,45,135], [-45,45], [0,180])
    close(op.aggregate_observations(jnp.tile(jnp.array([1.,3.,5.,9.]),2), seam,
                                   jnp.ones(8), min_coverage=.5).value, [4.,5.,4.,5.])


def test_hourly_monthly_scan_known_answer_jit_gradient():
    month, counts = op.noleap_month_index()
    assert len(month) == 8760 and counts[1] == 672
    close(counts, np.array([31,28,31,30,31,30,31,31,30,31,30,31])*24)
    def run(x):
        init = (jnp.zeros((12, 1)), jnp.zeros(12, dtype=jnp.int64))
        def step(carry, sample):
            value, m = sample
            return op.accumulate_sample(carry, value, m), None
        carry, _ = jax.lax.scan(step, init, (x, jnp.asarray(month)))
        return op.finish_means(carry, counts)
    x = jnp.arange(8760., dtype=jnp.float64)[:,None]
    start = np.r_[0, np.cumsum(counts)[:-1]]
    expected = (start + (counts-1)/2)[:,None]
    close(run(x), expected)
    close(jax.jit(run)(x), expected)
    grad = jax.grad(lambda a: run(a)[1,0])(x)
    close(grad[744:1416], np.full((672,1), 1/672))
    close(grad[:744], 0)
    assert np.isnan(op.finish_means((jnp.ones((2,1)), jnp.array([2,0])), [3,0])).all()
    assert np.isnan(run(x.at[750,0].set(jnp.nan))[1,0])


def test_lai_cover_known_answer_jit_and_fd():
    f = lambda c: op.lai_grid_mean(c, 50., .25)
    close(f(200.), 1.)
    close(jax.jit(f)(200.), 1.)
    ad = jax.grad(f)(200.)
    close(ad, .005)
    fd = (f(200.+1e-4)-f(200.-1e-4))/(2e-4)
    np.testing.assert_allclose(ad, fd, rtol=1e-7, atol=ATOL)
    close(op.lai_grid_mean(200., 50., 0.), 0.)
    assert np.isnan(op.lai_grid_mean(200., 0., .25))


def test_et_realized_sign_units_jit_gradient():
    x = jnp.array([1/86400, -2/86400, 0.])
    close(op.et_mm_day(x), [1., -2., 0.])
    close(jax.jit(op.et_mm_day)(x), [1.,-2.,0.])
    close(jax.grad(lambda a: jnp.sum(op.et_mm_day(a)))(x), np.full(3,86400.))


def test_gpp_units_jit_gradient():
    close(op.gpp_g_day(2/86400), 2.)
    close(jax.jit(op.gpp_g_day)(2/86400), 2.)
    close(jax.grad(op.gpp_g_day)(2/86400), 86400.)


def test_biomass_all_live_pools_and_month_ends():
    close(op.live_biomass(carbon()), [15.])
    close(jax.jit(op.live_biomass)(carbon()), [15.])
    close(jax.grad(lambda c: jnp.sum(op.live_biomass(carbon(c))))(2.), 15.)
    ends = jnp.arange(1.,25.).reshape(2,12,1)
    mask = jnp.ones_like(ends,dtype=bool).at[1,3,0].set(False)
    result, valid = op.annual_month_end_mean(ends, mask)
    close(result[0], [6.5])
    assert not valid[1,0] and np.isnan(result[1,0])
    f = lambda x: op.annual_month_end_mean(x, jnp.ones_like(x,dtype=bool))[0]
    close(jax.jit(f)(ends), [[6.5],[18.5]])
    close(jax.grad(lambda a: f(a)[0,0])(ends)[0], np.full((12,1),1/12))
    poisoned, support=op.annual_month_end_mean(ends.at[0,2,0].set(jnp.nan),
                                             jnp.ones_like(ends,dtype=bool))
    assert support[0,0] and np.isnan(poisoned[0,0])
    with pytest.raises(ValueError,match='12 month-end'):
        op.annual_month_end_mean(ends[:,:11], mask[:,:11])


def test_record_month_end_scan_sampling_and_gradient():
    # Twelve toy months of 1,2,...,12 hours: sharply distinguish time averages.
    month=jnp.asarray(np.repeat(np.arange(12),np.arange(1,13)))
    def run(x):
        def step(ends,sample):
            value,m=sample
            return op.record_month_end(ends,value,m),None
        ends,_=jax.lax.scan(step,jnp.full((12,1),jnp.nan),(x,month))
        return ends
    x=jnp.arange(78.,dtype=jnp.float64)[:,None]
    known=(np.cumsum(np.arange(1,13))-1)[:,None]
    close(run(x),known)
    close(jax.jit(run)(x),known)
    grad=jax.grad(lambda a:jnp.sum(run(a))/12)(x)
    expected=np.zeros((78,1))
    expected[known[:,0]]=1/12
    close(grad,expected)


def test_water_storage_frozen_once_and_optional_stores():
    # theta TOTAL: [0.2,0.3] * [0.1,0.4] = 140 mm, regardless of frozen split.
    state = MultiLayerLandState(jnp.ones((1,2))*260, jnp.zeros((1,2)),
        jnp.array([[.2,.3]]), jnp.zeros(1), jnp.zeros(1), jnp.array([5.]), jnp.zeros(1),
        surface_water=jnp.array([.007]), W_canopy=jnp.array([2.]),
        W_canopy_snow=jnp.array([3.]), snow_bands=jnp.array([[5.,5.]]),
        snow_ice_layers=jnp.array([[2.,3.]]), ice_bands=jnp.array([[4.,12.]]))
    dz, frac = jnp.array([.1,.4]), jnp.array([.25,.75])
    f = lambda s: op.total_water_storage(s, dz, band_fraction=frac)
    close(f(state), [167.])  # 140+5+7+2+3+10
    close(jax.jit(f)(state), [167.])
    grad = jax.grad(lambda theta: jnp.sum(f(state._replace(theta_soil=theta))))(state.theta_soil)
    close(grad, [[100.,400.]])
    bare = state._replace(surface_water=None, W_canopy=None,W_canopy_snow=None,ice_bands=None)
    close(op.total_water_storage(bare,dz), [145.])
    with pytest.raises(ValueError,match='fractions'):
        op.total_water_storage(state,dz)
    with pytest.raises(ValueError,match='CLM-ML'):
        op.total_water_storage(bare._replace(canopy_state=SimpleNamespace()),dz)


def test_grace_training_reference_no_validation_leak_and_gradient():
    x = jnp.array([[10.,7.],[14.,9.],[1000.,11.],[18.,13.]])
    valid = jnp.array([[True,False],[True,False],[False,False],[True,False]])
    anomaly, ref = op.training_anomaly(x,valid)
    close(ref[0],14.)
    close(anomaly[:,0],[-4.,0.,986.,4.])
    assert np.isnan(np.asarray(anomaly[:,1])).all()
    close(jax.jit(lambda a: op.training_anomaly(a,valid)[0])(x)[:,0],anomaly[:,0])
    close(op.training_anomaly(jnp.array([[20.,0.]]),valid[:1],reference=ref)[0][0,0],6.)
    close(jax.grad(lambda a: op.training_anomaly(a,valid)[0][0,0])(x)[:,0],
          [2/3,-1/3,0.,-1/3])
    assert np.isnan(op.training_anomaly(x.at[0,0].set(jnp.nan),valid)[1][0])


def test_soil_litter_three_som_fit_mean_jit_gradient():
    close(op.soil_carbon_stock(carbon()), [.240])
    close(jax.jit(op.soil_carbon_stock)(carbon()), [.240])
    close(jax.grad(lambda c: jnp.sum(op.soil_carbon_stock(carbon(c))))(1.),.240)
    # Hourly fit-window mean, not final state or month-end mean.
    carry = (jnp.zeros((1,1)),jnp.zeros(1,dtype=jnp.int64))
    for scale in (1.,2.,6.):
        carry = op.accumulate_sample(carry,op.soil_carbon_stock(carbon(scale)),0)
    close(op.finish_means(carry,[3]), [[.720]])


def test_soil_targets_loader_masks_sigma_and_coordinates(tmp_path):
    shape=(90,180)
    a=np.full(shape,10.)
    sigma=np.full(shape,5.)
    fraction=np.ones(shape)
    fraction[0,0]=.49
    sigma[0,1]=np.nan
    n=np.ones(shape,dtype=int)
    n[0,2]=0
    path=tmp_path/'soil.npz'
    fields=dict(lat=np.arange(-89,90,2),lon=np.arange(0,360,2),hwsd_stock=a,
                hwsd_sigma=sigma,hwsd_valid_frac=fraction,land_fraction=np.ones(shape),
                wosis_stock=a*2,wosis_sigma=sigma,wosis_n=n)
    np.savez(path,**fields)
    got=op.load_soil_targets(path)
    assert not got['hwsd'][2][0,0] and np.isnan(got['hwsd'][0][0,0])
    assert not got['wosis'][2][0,1] and not got['wosis'][2][0,2]
    close(got['wosis'][0][1,0],20.)
    close(got['hwsd'][1][1,0],5.)
    assert 'hwsd_mineral' not in got
    fields.update(hwsd_mineral_stock=a/2,hwsd_mineral_sigma=sigma,hwsd_mineral_frac=fraction[::-1])
    np.savez(path,**fields)
    mineral=op.load_soil_targets(path)['hwsd_mineral']
    close(mineral[0][1,0],5.)
    assert not mineral[2][89,0] and mineral[2][0,0] and not mineral[2][0,1]
    fields['lon']=np.arange(1,361,2)
    np.savez(path,**fields)
    with pytest.raises(ValueError,match='coordinates'):
        op.load_soil_targets(path)


def test_containing_column_boundaries_and_periodic_seam():
    close(op.containing_column([-90,-89,0,90],[0,-1,359,361]),[0,0,8100,16021])
    # -1 is included in zero-centred cell; +1 goes into next.
    close(op.containing_column([1,1,1],[-1.001,-1.,1.]),[8279,8100,8101])
    with pytest.raises(ValueError):
        op.containing_column([91],[0])
    with pytest.raises(ValueError):
        op.containing_column([0],[np.nan])


def test_daily_tower_coverage_missing_qc_and_leap_day():
    times=np.arange(np.datetime64('2012-02-28'),np.datetime64('2012-03-02'),
                    np.timedelta64(30,'m'))
    x=np.arange(len(times),dtype=float)
    qc=np.ones(len(times),dtype=bool)
    qc[:9]=False  # 39 valid => pass; next ordinary day 38 => fail.
    qc[96:106]=False
    days, got=op.daily_tower_targets(times,x,qc,min_valid_fraction=.8)
    assert list(days.astype(str))==['2012-02-28','2012-03-01']
    close(got.value[0],28.)  # mean of 9..47
    assert not got.valid[1] and np.isnan(got.value[1])
    close(got.coverage,[39/48,38/48])
    shifted_days, shifted=op.daily_tower_targets(times+np.timedelta64(15,'m'),x,qc,min_valid_fraction=.8)
    assert np.array_equal(days,shifted_days)
    close(shifted.value[0],28.)
    assert np.isnan(shifted.value[1])
    days, got=op.daily_tower_targets(times[9:48],x[9:48],qc[9:48],min_valid_fraction=.8)
    close(got.coverage,[39/48])
    with pytest.raises(ValueError,match='unique'):
        op.daily_tower_targets(np.r_[times,times[:1]],np.r_[x,0],np.r_[qc,True],min_valid_fraction=.8)
    with pytest.raises(ValueError,match='phase'):
        op.daily_tower_targets(times+np.timedelta64(1,'m'),x,qc,min_valid_fraction=.8)


def test_representativeness_error_quadrature_jit_gradient():
    close(op.add_representativeness_error(3.,4.),5.)
    close(jax.jit(op.add_representativeness_error)(3.,4.),5.)
    close(jax.grad(lambda r: op.add_representativeness_error(3.,r))(4.),.8)
    assert np.isnan(op.add_representativeness_error(0.,4.))


def test_fluxnet_native_holdout_pft_all_years_and_no_coarse_leak():
    pft=np.repeat([1,2],10)
    observed=np.ones(20,dtype=bool)
    held=op.fluxnet_holdout(pft,observed,fraction=.2,seed=20261222)
    assert held[:10].sum()==2 and held[10:].sum()==2
    assert np.array_equal(held,op.fluxnet_holdout(pft,observed,fraction=.2,seed=20261222))
    assert np.broadcast_to(held,(23,20)).sum()==92
    w=SimpleNamespace(src_indices=jnp.array([[0,1],[2,3]]),weights=jnp.array([[.5,.5],[1.,0.]]))
    close(op.uncontaminated_training_cells(w,[True,False,False,True]),[False,True])
    no_obs=op.fluxnet_holdout(pft,np.zeros(20,dtype=bool),fraction=.2,seed=20261222)
    assert not no_obs.any()


def test_local_last_record_year_split():
    times=np.array(['2010-01-01','2011-06-01','2012-01-01','2012-02-02'],dtype='datetime64[D]')
    close(op.local_last_year_holdout(times),[False,False,True,True])
    with pytest.raises(ValueError):
        op.local_last_year_holdout([])


def test_driver_month_loader_weights_biomass_and_grace_sigma(tmp_path):
    import xarray as xr
    x=np.arange(1.,9.).reshape(1,2,4)
    fields={name:(('time','lat','lon'), x.copy()) for name in
        ('LAI','ET','gpp_fluxnet','et_fluxnet','agb_yan','bgb_yan','LWE_normalized')}
    fields['LWE_uncertainty']=(('time','lat','lon'),np.full_like(x,4.))
    fields['gpp_fluxnet_weight']=(('time','lat','lon'),np.full_like(x,3.))
    fields['et_fluxnet_weight']=(('time','lat','lon'),np.full_like(x,2.))
    ds=xr.Dataset(fields,coords={'time':np.array(['2010-01-16'],dtype='datetime64[D]'),
                                'lat':[-45.,45.],'lon':[0.,90.,180.,270.]})
    path=tmp_path/'driver.nc'
    ds.to_netcdf(path)
    w=op.spatial_weights(ds.lat,ds.lon,[-45,45],[45,225])
    streams,sigma=op.load_driver_month(path,'2010-01',w,np.ones(8),
                                     model_land_fraction=np.ones(4),
                                     groundwater_ok=jnp.array([True,False,True,True]),
                                     glacier_columns=np.zeros(4,bool))
    close(streams['biomass'].value,[1.5,3.5,5.5,7.5])          # half of the dry matter is carbon
    close(streams['gpp_fluxnet'].weight,[3.,3.,3.,3.])
    assert 'TROPOMI' not in streams                            # not asked for
    close(np.asarray(sigma)[[0,2,3]],[4.,4.,4.])  # no sqrt(N)
    assert not streams['GRACE'].valid[1] and np.isnan(sigma[1])
    masked,_=op.load_driver_month(path,'2010-01',w,np.ones(8),
        model_land_fraction=np.ones(4),
        groundwater_ok=np.ones(4,bool),glacier_columns=np.zeros(4,bool),
        native_training=np.zeros(8,bool))
    assert not masked['gpp_fluxnet'].valid.any()
    close(masked['LAI'].value,[1.5,3.5,5.5,7.5])
    with pytest.raises(ValueError,match='exactly one record'):
        op.load_driver_month(path,'2011-01',w,np.ones(8),groundwater_ok=np.ones(4,bool),
                             model_land_fraction=np.ones(4),
                             glacier_columns=np.zeros(4,bool))


def test_weather_of_the_fluorescence_network():
    """The share of the sunlight that passes the air, against the sun above it added up over every hour angle of every day."""
    def above(lat, days):                                                            # MJ/m2/day
        angle, tilt = np.deg2rad(np.arange(0, 360, .25)), np.deg2rad(23.45) * np.sin(2 * np.pi * (days[:, None] - 80) / 365)
        height = np.sin(np.deg2rad(lat)) * np.sin(tilt) + np.cos(np.deg2rad(lat)) * np.cos(tilt) * np.cos(angle)
        return constants.S_0 * .0864 * np.maximum(height, 0).mean()
    sunlight, warmth, dryness, lat = np.array([20., 0., 5., 5.]), np.array([25., -30., 10., 9.]), np.array([np.e, 1., 0., 1.]), np.array([0., 80., 45., 0.])
    for month, days in (('2019-12', np.arange(335, 366)), ('2020-02', np.arange(32, 60))):
        got = op.fluorescence_weather(sunlight, warmth, dryness, lat, month)
        np.testing.assert_allclose(got[:, 1], [v / above(at, days) if above(at, days) > .5 else 0. for v, at in zip(sunlight, lat)], rtol=1e-4)
        close(got[:, [0, 2, 3]], [[20., 25., 1.], [0., -30., 0.], [5., 10., np.log(.1)], [5., 9., 0.]])


def small_network(seed=0):
    r = np.random.default_rng(seed)
    return dict(centre=r.normal(0, 1, 4), spread=r.uniform(1, 2, 4), constant=r.normal(-3, .1, 2), plants=r.normal(0, .3, (2, 10)),
                inner=r.normal(0, .3, (2, 4, 3)), shift=r.normal(0, .3, (2, 3)), outer=r.normal(0, .3, (2, 3)))


def test_yield_of_the_fluorescence_network_is_the_geometric_mean_of_its_parts():
    n, r = small_network(), np.random.default_rng(1)
    weather, cover = r.normal(0, 2, (5, 4)), r.uniform(0, 60, (10, 5))
    cover[3, 2] = np.nan                                                              # an unknown cover counts as none
    want = []
    for c in range(5):
        logs = [n['constant'][k] + sum(n['plants'][k, p] * np.nan_to_num(cover[p, c]) / 100 for p in range(10))
                + sum(n['outer'][k, h] * np.tanh(n['shift'][k, h] + sum((weather[c, i] - n['centre'][i]) / n['spread'][i] * n['inner'][k, i, h] for i in range(4)))
                      for h in range(3)) for k in range(2)]
        want.append(np.exp(np.mean(logs)))
    np.testing.assert_allclose(op.fluorescence_yield(n, weather, cover), want, rtol=1e-12)


def test_tropomi_and_its_yield_are_means_over_the_same_cells(tmp_path):
    """Two cells to a column: one unseen, one with too few soundings, one half sea, one without weather.  Photosynthesis times yield is then what is measured."""
    import xarray as xr
    r, shape, n = np.random.default_rng(2), (1, 2, 4), small_network()
    fields = {name: np.ones(shape) for name in ('LAI', 'ET', 'gpp_fluxnet', 'et_fluxnet', 'gpp_fluxnet_weight', 'et_fluxnet_weight', 'agb_yan', 'bgb_yan',
                                                'LWE_normalized', 'LWE_uncertainty')}
    fields |= dict(SOLR=r.uniform(5, 20, shape), T_mean=r.uniform(0, 20, shape), VPD=r.uniform(1, 20, shape))
    fields['VPD'][0, 1, 3] = np.nan
    cover = {k: r.uniform(0, 10, shape[1:]) for k in op.DRIVER_PLANT_COVER}
    where = dict(lat=[45., -45.], lon=[0., 90., 180., 270.])                          # from north to south
    xr.Dataset({k: (('time', 'lat', 'lon'), v) for k, v in fields.items()} | {k: (('lat', 'lon'), v) for k, v in cover.items()},
               coords=dict(time=[np.datetime64('2019-07-16')], **where)).to_netcdf(tmp_path / 'driver.nc')
    cells = np.stack([v.reshape(-1) for v in cover.values()])
    weather = op.fluorescence_weather(*(fields[k].reshape(-1) for k in op.FLUORESCENCE_WEATHER), np.repeat(where['lat'], 4), '2019-07')
    light = op.fluorescence_yield(n, weather, cells)
    grown = np.repeat([[5., 5., 2., 2., 9., 9., 0., 0.]], 2, axis=0)                   # photosynthesis of the four columns, the first two in the north
    seen, count = (grown * light).reshape(2, 2, 4), np.full((2, 2, 4), op.MIN_SOUNDINGS)
    seen[1, 0, 0], count[1, 0, 2], seen[1, 0, 2] = np.nan, op.MIN_SOUNDINGS - 1, 50.
    seen[1, 1, 3] = 3.                                                                 # where no yield is known
    xr.Dataset(dict(fluorescence=(('time', 'lon', 'lat'), seen.transpose(0, 2, 1)), soundings=(('time', 'lon', 'lat'), count.transpose(0, 2, 1))),
               coords=dict(time=np.array(['2019-06-01', '2019-07-01'], 'datetime64[ns]'), **where)).to_netcdf(tmp_path / 'tropomi.nc')
    w = op.spatial_weights([45., -45.], where['lon'], [-45, 45], [45, 225])
    land = np.array([1., 1., 1., .5, 1., .5, 1., 1.])
    how = dict(model_land_fraction=np.full(4, .5), groundwater_ok=np.ones(4, bool), glacier_columns=np.zeros(4, bool))
    got, _ = op.load_driver_month(tmp_path / 'driver.nc', '2019-07', w, land, fluorescence=(tmp_path / 'tropomi.nc', n), **how)
    value = lambda name: np.asarray(got[name].value)
    close(value('yield'), [(light[4] + .5 * light[5]) / 1.5, light[6], light[1], np.nan])      # south, then north: half of the last column's land is not enough
    np.testing.assert_allclose(value('TROPOMI'), value('yield') * [9., 0., 5., np.nan], rtol=1e-6)
    xr.open_dataset(tmp_path / 'tropomi.nc').isel(time=[0]).to_netcdf(tmp_path / 'other.nc')      # months without the satellite are empty, no error
    empty, _ = op.load_driver_month(tmp_path / 'driver.nc', '2019-07', w, land, fluorescence=(tmp_path / 'other.nc', n), **how)
    assert np.isnan(np.stack([empty['TROPOMI'].value, empty['yield'].value])).all()


def test_driver_targets_are_on_the_land_area_basis(tmp_path):
    """Land LAI 4, biomass 10 (5 of it carbon), ET 2; ET is contaminated where water is open."""
    import xarray as xr
    land = np.array([1.0, 0.96, 0.6, 0.4])
    cell = lambda v: (('time', 'lat', 'lon'), np.tile(np.asarray(v, float), (1, 2, 1)))
    fields = {'LAI': cell(4 * land), 'agb_yan': cell(7 * land), 'bgb_yan': cell(3 * land),
              'ET': cell([2., 2., 9., 9.])}
    for name in ('gpp_fluxnet', 'et_fluxnet', 'LWE_normalized', 'LWE_uncertainty',
                 'gpp_fluxnet_weight', 'et_fluxnet_weight'):
        fields[name] = cell(np.ones(4))
    ds = xr.Dataset(fields, coords={'time': [np.datetime64('2010-01-16')], 'lat': [-45., 45.],
                                    'lon': [0., 90., 180., 270.]})
    path = tmp_path / 'basis.nc'
    ds.to_netcdf(path)
    same_grid = op.spatial_weights(ds.lat, ds.lon, ds.lat, ds.lon)
    got, _ = op.load_driver_month(path, '2010-01', same_grid, np.tile(land, 2),
                                  model_land_fraction=np.tile(land, 2),
                                  groundwater_ok=np.ones(8, bool), glacier_columns=np.zeros(8, bool))
    close(np.asarray(got['LAI'].value)[:3], [4., 4., 4.])
    close(np.asarray(got['biomass'].value)[:3], [5., 5., 5.])
    assert not got['LAI'].valid[3] and not got['biomass'].valid[3]
    close(np.asarray(got['ET'].value)[:2], [2., 2.])
    ds.transpose('time', 'lon', 'lat').to_netcdf(tmp_path / 'turned.nc')       # same file, axes stored the other way round
    turned, _ = op.load_driver_month(tmp_path / 'turned.nc', '2010-01', same_grid, np.tile(land, 2),
                                     model_land_fraction=np.tile(land, 2),
                                     groundwater_ok=np.ones(8, bool), glacier_columns=np.zeros(8, bool))
    np.testing.assert_array_equal(turned['LAI'].value, got['LAI'].value)
    assert not got['ET'].valid[2] and not got['ET'].valid[3]


def test_driver_month_requires_observed_model_land(tmp_path):
    import xarray as xr
    # First column is half unknown; third has known cover but half missing data.
    land = op.native_land_fraction([4., np.nan, 0., 0., 4., 4.], np.ones(6, bool))
    x = np.array([2., 8., 4., 10., 2., np.nan]).reshape(1, 2, 3)
    fields = {name: (('time', 'lat', 'lon'), x.copy()) for name in
        ('LAI', 'ET', 'gpp_fluxnet', 'et_fluxnet', 'agb_yan',
         'bgb_yan', 'LWE_normalized')}
    for name in ('LWE_uncertainty', 'gpp_fluxnet_weight', 'et_fluxnet_weight'):
        fields[name] = (('time', 'lat', 'lon'), np.full_like(x, 4.))
    ds = xr.Dataset(fields, coords={'time': [np.datetime64('2010-01-16')],
                                    'lat': [-45., 45.], 'lon': [0., 120., 240.]})
    path = tmp_path / 'seen_land.nc'
    ds.to_netcdf(path)
    w = SimpleNamespace(src_indices=jnp.arange(6).reshape(3, 2),
                        weights=jnp.full((3, 2), .5))
    kwargs = dict(groundwater_ok=np.ones(3, bool), glacier_columns=np.zeros(3, bool))
    streams, sigma = op.load_driver_month(path, '2010-01', w, land,
                                         model_land_fraction=np.ones(3), **kwargs)
    for name in ('LAI', 'ET', 'biomass', 'GRACE'):
        target = streams[name]
        assert np.array_equal(target.valid, [False, True, False]), name
        assert np.isnan(np.asarray(target.value)[[0, 2]]).all(), name
        assert np.array_equal(np.asarray(target.weight)[[0, 2]], [0., 0.]), name
        # Existing aggregation is the bit-for-bit baseline on retained support.
        data = x.ravel()                           # biomass: half of twice x
        if name in ('LAI', 'biomass'):
            data = op.per_land_area(data, land)
        baseline = op.aggregate_observations(data, w, land, min_coverage=.5)
        for field in ('value', 'weight', 'coverage'):
            assert (np.asarray(getattr(target, field))[1:2].tobytes()
                    == np.asarray(getattr(baseline, field))[1:2].tobytes()), (name, field)
    assert np.isnan(np.asarray(sigma)[[0, 2]]).all()
    assert np.asarray(sigma)[1:2].tobytes() == np.array([4.]).tobytes()
    for name in ('gpp_fluxnet', 'et_fluxnet'):
        assert np.asarray(streams[name].valid).all()
        flux = x.ravel() / op.TOWER_ENERGY_CLOSURE if name == 'et_fluxnet' else x.ravel()
        baseline = op.aggregate_observations(flux, w, land, min_coverage=0.,
                                              quality=np.full(6, 4.))
        for actual, expected in zip(streams[name], baseline):
            assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
    # Exactly half the model land is observed: the voted >= boundary stays valid.
    boundary, _ = op.load_driver_month(path, '2010-01', w, land,
        model_land_fraction=np.array([.96, 1., .96]), **kwargs)
    for name in ('LAI', 'ET', 'biomass', 'GRACE'):
        assert np.asarray(boundary[name].valid).all(), name


def test_native_land_fraction_unknown_water_is_not_land():
    got = op.native_land_fraction([[0., 25., np.nan, 100., 0.]], [True, True, True, True, False])
    close(got, [1., 0.75, 0., 0., 0.])
    with pytest.raises(ValueError, match='percentage'):
        op.native_land_fraction([120.], [True])


def test_mixed_cells_average_by_land_area_and_keep_coverage():
    """Two targets, two native cells each: land-area mean, and a dropped watery cell."""
    w = op.spatial_weights(np.array([-45., 45.]), np.array([0., 90., 180., 270.]),
                           np.array([-45., 45.]), np.array([45., 225.]))
    land = np.array([1.0, 0.5, 0.9, 0.49])           # 0.5 is kept, 0.49 is dropped
    on_land = np.array([6.0, 3.0, 2.0, 50.0])        # true mean over each cell's land
    whole_cell = np.tile(on_land * land, 2)
    got = op.aggregate_observations(op.per_land_area(whole_cell, np.tile(land, 2)), w,
                                    np.tile(land, 2), min_coverage=0.5)
    close(np.asarray(got.value)[:2], [(6 * 1.0 + 3 * 0.5) / 1.5, 2.0])
    close(np.asarray(got.coverage)[:2], [1.0, 0.9 / 1.39])
    strict = op.aggregate_observations(op.per_land_area(whole_cell, np.tile(land, 2)), w,
                                       np.tile(land, 2), min_coverage=0.7)
    assert strict.valid[0] and not strict.valid[1]


def test_driver_lai_zero_fill_glacier_excluded_nonice_zero_retained(tmp_path):
    import xarray as xr
    from legoesm.land.boundary_data import glacier_mask
    # Existing static model mask: southern ice and Greenland-like northern ice.
    # Fourth column is non-ice bare land with a legitimate zero LAI.
    gsd = SimpleNamespace(f_glacier=jnp.array([[.9, 0., .8, 0.]]),
                          f_land=jnp.array([[.1, 1., .2, 1.]]),
                          f_lake=jnp.zeros((1, 4)))
    ice = glacier_mask(gsd)
    close(ice, [True, False, True, False])
    x = np.array([0., 2., 0., 0.]).reshape(1, 2, 2)
    fields = {name: (('time', 'lat', 'lon'), x.copy()) for name in
        ('LAI', 'ET', 'gpp_fluxnet', 'et_fluxnet', 'agb_yan',
         'bgb_yan', 'LWE_normalized')}
    for name in ('LWE_uncertainty', 'gpp_fluxnet_weight', 'et_fluxnet_weight'):
        fields[name] = (('time', 'lat', 'lon'), np.ones_like(x))
    ds = xr.Dataset(fields, coords={'time': [np.datetime64('2010-01-16')],
                                    'lat': [-45., 45.], 'lon': [0., 180.]})
    path = tmp_path / 'ice_fill.nc'
    ds.to_netcdf(path)
    w = op.spatial_weights(ds.lat, ds.lon, ds.lat, ds.lon)
    kwargs = dict(model_land_fraction=np.ones(4), groundwater_ok=np.ones(4, bool), glacier_columns=ice)
    streams, _ = op.load_driver_month(path, '2010-01', w, np.ones(4), **kwargs)
    lai = streams['LAI']
    close(lai.valid, [False, True, False, True])
    assert np.isnan(np.asarray(lai.value)[[0, 2]]).all()
    close(np.asarray(lai.value)[[1, 3]], [2., 0.])
    close(lai.weight, [0., 1., 0., 1.])
    # Non-vacuity: the same finite zeros qualify without the ice exclusion.
    unmasked, _ = op.load_driver_month(path, '2010-01', w, np.ones(4),
        model_land_fraction=np.ones(4),
        groundwater_ok=np.ones(4, bool), glacier_columns=np.zeros(4, bool))
    assert np.asarray(unmasked['LAI'].valid).all()
    close(unmasked['LAI'].value, [0., 2., 0., 0.])
    # F1 authorizes an LAI correction; other streams are audited separately.
    close(streams['ET'].value, [0., 2., 0., 0.])
    with pytest.raises(ValueError, match='glacier column mask shape'):
        op.load_driver_month(path, '2010-01', w, np.ones(4),
            model_land_fraction=np.ones(4),
            groundwater_ok=np.ones(4, bool), glacier_columns=np.zeros(3, bool))


def test_local_tower_loader_corrected_le_units_and_column(tmp_path):
    import xarray as xr
    times=np.arange(np.datetime64('2010-01-01'),np.datetime64('2010-01-02'),np.timedelta64(30,'m'))
    ds=xr.Dataset({name:('time',np.full(48,value)) for name,value in
        [('gpp_obs',2.),('le_obs_corr',40.),('le_obs',400.),('valid',1.)]},coords={'time':times})
    ds['valid'].values[24:]=0  # forcing gaps are independent of observed fluxes
    path=tmp_path/'site.nc'
    ds.to_netcdf(path)
    got=op.load_local_tower(path,latitude=50.,longitude=10.,require_forcing_valid=False)
    close(got['GPP'].value,[2.0755008])
    close(got['LE'].value,[40.])
    close(got['column'],70*180+5)
    assert got['holdout'].all()
    gated=op.load_local_tower(path,latitude=50.,longitude=10.,require_forcing_valid=True)
    assert not gated['GPP'].valid.any() and not gated['LE'].valid.any()
