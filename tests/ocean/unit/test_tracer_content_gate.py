"""Gate: no lateral tracer operator makes heat or salt, on any grid that runs over topography.

One model step without forcing and WITHOUT the global conservation fixer, which would
hide a leak by a uniform correction.  Rough sea floor with partial bottom cells, a
sloping sea surface, an island, random T and S.  Two demands on every option:

* sum(area * live thickness * tracer) is unchanged to round-off, and so is the volume;
* the wet cells do not notice which values are stored below the sea floor.

A new lateral operator or filter gets a line in the tables below.  The overflow
step (BBL) runs after the model's step and has content tests of its own in
test_bbl_adv.py and test_bbl_adv_mpas.py.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate)

DT = 300.0
LATLON = {
    "advection only": {},
    "K_h": dict(K_h=1.0e5),
    "K_bih": dict(K_bih=1.0e16),
    "K_h and K_bih": dict(K_h=1.0e5, K_bih=1.0e16),
    "GM/Redi centered": dict(gm_redi=GMRediConfig(slope_scheme="centered")),
    "GM/Redi triads": dict(gm_redi=GMRediConfig(slope_scheme="triads")),
    "GM/Redi nemo_iso_lap": dict(gm_redi=GMRediConfig(slope_scheme="nemo_iso_lap", kappa_GM=0.0)),
}
MPAS = {
    "advection only": {},
    "K_h": dict(K_h=1.0e5),
    "K_bih": dict(K_bih=1.0e16),
    "GM/Redi": dict(gm_redi=GMRediConfig(slope_scheme="centered")),
}


@pytest.fixture(autouse=True)
def _fp64():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _latlon(option, tripole=False):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.tripole import create_synthetic_tripole
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import replace_land_mask, rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    grid = (create_synthetic_tripole if tripole else create_latlon_grid)(12, 16)
    z = create_ocean_z_star(6, H_max=3000.0)
    state = rest_state_latlon_cgrid_ocean(grid, z, H_max=3000.0, land_lat_threshold=90.0)
    land = state.land_mask.data.at[0].set(0.0).at[5:7, 4].set(0.0)
    state = replace_land_mask(state, land if tripole else land.at[-1].set(0.0))
    cfg = LatLonCGridOceanConfig.from_flat(**{**dict(
        use_conservation_fixer=False, implicit_vertical_mixing=True,
        barotropic_solver="implicit_cn", enable_runtime_checks=False), **option})
    return lambda zc: LatLonCGridOceanModel(grid, zc, cfg), state, z, grid.area, cfg


def _tripole(option):
    return _latlon(option, tripole=True)


def _mpas(option):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    mesh, z = create_voronoi_mesh(2), create_ocean_z_star(6, H_max=3000.0)
    state = rest_state_mpas_ocean(mesh, z)
    state = state._replace(land_mask=state.land_mask.replace(data=state.land_mask.data.at[7:9].set(0.0)))
    cfg = MPASOceanConfig(use_conservation_fixer=False)._replace(**option)
    return lambda zc: MPASOceanModel(mesh, zc, cfg), state, z, mesh.areaCell, cfg


@pytest.mark.parametrize("core, name", [(_latlon, n) for n in LATLON] + [(_tripole, n) for n in LATLON] + [(_mpas, n) for n in MPAS])
def test_one_step_keeps_heat_and_salt_and_ignores_the_rock(core, name):
    model, state, z, area, cfg = core((MPAS if core is _mpas else LATLON)[name])
    rng = np.random.default_rng(0)
    wet = np.asarray(state.land_mask.data) > 0.5
    H = jnp.asarray(np.where(wet, rng.uniform(300.0, 3000.0, wet.shape), 0.0))
    zc = create_partial_cell_coordinate(z, H)
    active = np.asarray(zc.is_active) & wet[..., None]
    T, S = (rng.uniform(a, b, active.shape) for a, b in ((-1.0, 9.0), (33.0, 36.0)))
    state = state._replace(
        H_bathy=state.H_bathy.replace(data=H),
        eta=state.eta.replace(data=jnp.asarray(np.where(wet, rng.uniform(-0.5, 0.5, wet.shape), 0.0))))
    step = model(zc).step

    def run(fill_T, fill_S):
        s0 = state._replace(T=state.T.replace(data=jnp.asarray(np.where(active, T, fill_T))),
                            S=state.S.replace(data=jnp.asarray(np.where(active, S, fill_S))))
        return s0, step(s0, DT)

    def content(s, x):
        h = compute_layer_thickness(s.eta.data, H, zc, min_water_column_m=cfg.min_water_column_m)
        return np.asarray(area * wet)[..., None] * np.asarray(h) * np.asarray(x) * active

    s0, s1 = run(0.0, 0.0)
    assert np.abs(np.asarray(s1.T.data) - np.asarray(s0.T.data))[active].max() > 0.0
    for a, b in ((1.0, 1.0), (s0.T.data, s1.T.data), (s0.S.data, s1.S.data)):
        old, new = content(s0, a), content(s1, b)
        assert abs(new.sum() - old.sum()) < 1e-12 * np.abs(old).sum()
    _, other = run(20.0, 5.0)
    for x in ("T", "S", "eta"):
        a, b = (np.asarray(getattr(s, x).data) for s in (s1, other))
        w = wet if x == "eta" else active
        np.testing.assert_allclose(a[w], b[w], rtol=0, atol=1e-11)
