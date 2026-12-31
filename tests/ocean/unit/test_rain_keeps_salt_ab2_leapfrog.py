"""Heat and salt budgets of the AB2 and leap-frog steps when the layers change
thickness (#3489): rain brings no salt, and a moving surface makes neither."""
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

DT = 1800.0
DEPTH = 400.0
STEPPERS = {
    "forward_euler": {},
    "ab2": {},
    "ab2_advective": {"outer_integrator": "ab2", "ab2_scope": "advective"},
    "leapfrog": {"coriolis_scheme": "explicit_ab2", "vorticity_scheme": "een_total"},
}


@pytest.fixture(autouse=True)
def _fp64():
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)


def _run(stepper, rain, n_steps=12, uniform=False, restart_path=None, **cfg_kw):
    """Contents [K m3, PSU m3] and sea volume [m3] before and after, final state."""
    grid = create_latlon_grid(8, 16)
    z_coord = create_ocean_z_star(n_levels=4, H_max=DEPTH)
    state = rest_state_latlon_cgrid_ocean(grid, z_coord, H_max=DEPTH, land_lat_threshold=80.0)
    lat = np.asarray(grid.lat)[:, None]
    lon = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)[None, :]
    wet = state.land_mask.data
    # a surface bump sets the layers in motion
    state = state._replace(eta=state.eta.replace(
        data=0.5 * jnp.asarray(np.cos(lat) * np.sin(2 * lon)) * wet))
    if uniform:
        state = state._replace(T=state.T.replace(data=0 * state.T.data + 10.0),
                               S=state.S.replace(data=0 * state.S.data + 35.0))
    else:
        front = jnp.asarray(np.tanh(3 * lat) * np.ones((1, 16)))[..., None]
        state = state._replace(T=state.T.replace(data=state.T.data + 4.0 * front),
                               S=state.S.replace(data=state.S.data + 0.5 * front))
    cfg = LatLonCGridOceanConfig.from_flat(**{
        "outer_integrator": stepper, "A_h": 2.0e4, "K_h": 1.0e3, "bottom_drag_r": 1.0e-3,
        "n_barotropic_substeps": 30, "enable_runtime_checks": False,
        "implicit_vertical_mixing": True, "use_conservation_fixer": False,
        "freshwater_closure": "real_freshwater", "frictional_heating": False,
        **STEPPERS[stepper], **cfg_kw})
    model = LatLonCGridOceanModel(grid, z_coord, cfg)
    z = jnp.zeros_like(state.eta.data)
    water = FreshwaterForcing(rain * (1.0 + 0.5 * jnp.asarray(np.sin(lon))) + z, z, z, z)
    area = np.asarray(grid.area) * np.asarray(wet)

    def budget(s):
        h = np.asarray(compute_layer_thickness(
            s.eta.data, s.H_bathy.data, z_coord, min_water_column_m=cfg.min_water_column_m))
        return [float((area[..., None] * h * np.asarray(x)).sum())
                for x in (s.T.data, s.S.data, np.ones_like(h))]
    before = budget(state)
    initial_state = state
    for i in range(n_steps):
        state = model.step(state, dt=DT, freshwater=water)
        if restart_path is not None and i + 1 == n_steps // 2:
            from legoesm.ocean.restart import load_run_restart, save_run_restart

            save_run_restart(restart_path, state, step=i + 1,
                             time_days=0.0, grid_type="latlon")
            state, _, _ = load_run_restart(restart_path, initial_state, grid_type="latlon",
                                           ocean_config=cfg)
    return before, budget(state), state


@pytest.mark.parametrize("stepper", STEPPERS)
def test_rain_changes_no_salt(stepper):
    """60 mm of rain in six hours: more water, the same salt."""
    before, after, _ = _run(stepper, rain=60.0 / (12 * DT))
    print(f"MEASURED {stepper} salt {after[1] / before[1] - 1:.3e} volume {after[2] / before[2] - 1:.3e}")
    assert after[2] / before[2] - 1 > 1e-4
    assert abs(after[1] / before[1] - 1) < 1e-13


@pytest.mark.parametrize("stepper", STEPPERS)
def test_every_step_runs_in_single_precision(stepper):
    """With 64-bit types allowed AB2 hands its old velocity over in fp64, and the
    Coriolis passes refused to mix the two."""
    set_policy(PrecisionPolicy.fp32())
    before, after, _ = _run(stepper, rain=60.0 / (12 * DT), n_steps=4)
    print(f"MEASURED {stepper} fp32 salt {after[1] / before[1] - 1:.3e} volume {after[2] / before[2] - 1:.3e}")
    assert after[2] / before[2] - 1 > 3e-5
    assert abs(after[1] / before[1] - 1) < 1e-6


@pytest.mark.parametrize("stepper", STEPPERS)
def test_moving_surface_changes_no_heat_and_no_salt(stepper):
    before, after, _ = _run(stepper, rain=0.0)
    print(f"MEASURED {stepper} dry heat {after[0] / before[0] - 1:.3e} salt {after[1] / before[1] - 1:.3e}")
    assert abs(after[0] / before[0] - 1) < 1e-13
    assert abs(after[1] / before[1] - 1) < 1e-13


@pytest.mark.parametrize("stepper", STEPPERS)
def test_uniform_salt_stays_nearly_uniform(stepper):
    """The thickness itself is not extrapolated, so AB2 keeps a uniform tracer
    only approximately as thickness changes: 5e-4 PSU after 12 steps in this box."""
    _, _, s = _run(stepper, rain=0.0, uniform=True)
    wet = np.asarray(s.land_mask.data) > 0
    off = np.abs(np.asarray(s.S.data)[wet] / 35.0 - 1).max()
    print(f"MEASURED {stepper} uniform salt off by {35 * off:.3e} PSU, eta {np.abs(np.asarray(s.eta.data)[wet]).max():.3f} m")
    assert off < (1e-4 if stepper.startswith("ab2") else 1e-12)


@pytest.mark.parametrize("stepper", ["ab2", "ab2_advective"])
def test_content_carry_restart_continues_the_same_trajectory(tmp_path, stepper):
    """A live content carry survives save/load and the next two rainy steps."""
    before, continuous, state = _run(stepper, rain=60.0 / (12 * DT), n_steps=4)
    _, resumed, got = _run(stepper, rain=60.0 / (12 * DT), n_steps=4,
                           restart_path=tmp_path / "restart.npz")
    assert abs(resumed[1] / before[1] - 1) < 1e-13
    np.testing.assert_array_equal(resumed, continuous)
    for name in ("T", "S", "u", "v", "eta", "T_incr_prev", "S_incr_prev"):
        np.testing.assert_array_equal(getattr(got, name).data, getattr(state, name).data)
