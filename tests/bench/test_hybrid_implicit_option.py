"""The benchmark flag selects the actual experimental model step."""
from types import SimpleNamespace
import json
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.core.field import Field
from legoesm.core.precision import get_policy,set_policy,PrecisionPolicy
from legoesm.grids.gaussian import create_gaussian_grid
from scripts.bench import bench_dycores_era5_3h as bench


def test_implicit_option_routes_to_new_step(tmp_path,monkeypatch):
    previous=get_policy();set_policy(PrecisionPolicy.fp64())
    try:
        grid,coord=create_gaussian_grid(5),bench.levels(jnp.float64)
        state=pe.isothermal_rest_state_spectral(grid,coord,perturbation_amplitude=.1,
            tracers={bench.TRACER:Field(jnp.full((grid.n_lat,grid.n_lon,coord.n_levels),.001),name=bench.TRACER)})
        model=pe.SpectralPrimitiveEquationModel(grid,coord,pe.SpectralPEConfig(
            hyperdiff_coeff=0.,energy_fixer=True,fix_mass=True,anchor_mass_to_initial=True))
        def wrong_step(*args):raise AssertionError('the benchmark selected the old step')
        monkeypatch.setattr(model,'step',wrong_step)
        args=SimpleNamespace(core='spectral_h',precision='fp64',dt=300.,hours=300/3600,
            hybrid_implicit=True,resolution=5)
        path=tmp_path/'forecast.npz'
        assert not bench.advance(args,model,grid,coord,np.asarray(grid.grid_area).ravel(),
            state,{'start':'synthetic','cells':grid.n_lat*grid.n_lon,'device':'cpu'},1,path,True)
        with np.load(path) as output:
            settings=json.loads(str(output['settings']))
            assert all(abs(v)<5.e-13 for v in settings['relative_change'].values())
    finally:set_policy(previous)
