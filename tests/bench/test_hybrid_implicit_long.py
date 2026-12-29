"""Small-grid temporal order and five-day dry stability regressions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.core.field import Field
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.timestepping.ssp_rk54 import ssp_rk54_step
from scripts.bench import bench_dycores_era5_3h as bench


@pytest.mark.slow
def test_small_grid_order_short_explicit_reference_and_five_day_stability():
    previous=get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        grid,coord=create_gaussian_grid(5),bench.levels(jnp.float64)
        model=pe.SpectralPrimitiveEquationModel(grid,coord,pe.SpectralPEConfig(
            hyperdiff_coeff=0.,sponge_tau=0.,sponge_del2_nu_top_m2s=0.,
            energy_fixer=True,fix_mass=True,anchor_mass_to_initial=True))
        q=.001*(1+.1*jnp.cos(grid.lat2d)*jnp.cos(grid.lon2d))[...,None]
        q=jnp.broadcast_to(q,(grid.n_lat,grid.n_lon,coord.n_levels))
        state=pe.isothermal_rest_state_spectral(grid,coord,perturbation_amplitude=0.,
            tracers={bench.TRACER:Field(q,name=bench.TRACER)})
        low=((grid.ls==3)&(grid.ms==1)).astype(jnp.complex128)
        state=state._replace(T_hat=state.T_hat.replace(data=state.T_hat.data+low[:,None]),
            div_hat=state.div_hat.replace(data=state.div_hat.data+low[:,None]*1.e-6),
            vor_hat=state.vor_hat.replace(data=state.vor_hat.data+low[:,None]*2.e-6),
            lnps_hat=state.lnps_hat.replace(data=state.lnps_hat.data+low*.001))
        state=model.prepare_hybrid_tracers(state)
        model.step_hybrid_implicit(state,300.).T_hat.data.block_until_ready()
        def integrate(dt,count):
            model.step_hybrid_implicit(state,dt).T_hat.data.block_until_ready()
            return jax.jit(lambda s:jax.lax.fori_loop(0,count,
                lambda _,x:model.step_hybrid_implicit(x,dt),s))(state)
        def error(a,b):
            af,bf=[bench.cell_fields('spectral_h',s,grid,coord) for s in (a,b)]
            return np.sqrt(sum(np.mean(((af[k]-bf[k])/scale)**2)
                for k,scale in {'u':1.,'v':1.,'T':1.,'ps':100.,'q':.001}.items()))
        runs=[integrate(dt,round(1200/dt)) for dt in [300.,150.,75.,37.5]]
        differences=np.asarray([error(a,b) for a,b in zip(runs[:-1],runs[1:])])
        assert min(np.log2(differences[:-1]/differences[1:]))>1.8
        explicit=jax.jit(lambda s:ssp_rk54_step(s,model.hybrid_implicit_tendency,10.))
        ref=state
        for _ in range(120):ref=explicit(ref)
        assert error(runs[-1],ref)<error(runs[0],ref)/16
        final=integrate(300.,1440)
        fields=bench.cell_fields('spectral_h',final,grid,coord)
        assert all(np.isfinite(v).all() for v in fields.values())
        assert fields['T'].min()>0 and fields['T'].max()<600
        assert fields['q'].min()>=0 and fields['q'].max()<.01
        assert np.hypot(fields['u'],fields['v']).max()<100
        assert float(jnp.min(coord.layer_thickness_dp(jnp.asarray(fields['ps']))))>0
        area=np.asarray(grid.grid_area).ravel()
        before=bench.budgets(bench.cell_fields('spectral_h',state,grid,coord),area)
        after=bench.budgets(fields,area)
        for k in before:assert abs(after[k]/before[k]-1)<5.e-13
    finally:
        set_policy(previous)
