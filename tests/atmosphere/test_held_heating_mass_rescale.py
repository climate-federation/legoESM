"""``rad_held_heating_mass_rescale``: between radiation calls the held heating
is Q*dp divided by the current layer mass (CAM rrtmg/radiation.F90
radiation_tend, conserve_energy), so a held step heats the column by exactly
the held flux divergence.  Budget: sum_k c_pd*dT/dt*dp/g of a held step minus
that of the radiation step = 0 (float64)."""
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics import combined as cmb
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
from legoesm.driver.config import ExperimentConfig
from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment
from legoesm.grids.vertical import create_sigma_coordinate

pytestmark = pytest.mark.skipif(jnp.zeros(1).dtype != jnp.float64, reason="needs JAX_ENABLE_X64=1")


def _column_power(heating, p_s, sigma):
    return np.sum(constants.c_pd * np.asarray(heating) * np.asarray(sigma.layer_thickness_dp(p_s)), -1) / constants.g


def test_rescaled_heating_keeps_the_column_power_of_the_radiation_step():
    sigma = create_sigma_coordinate(8)
    q = jnp.asarray(np.random.default_rng(0).normal(0.0, 2e-5, (3, 8)))
    p_rad = jnp.array([1.0e5, 9.0e4, 6.0e4])
    p_now = p_rad * jnp.array([1.02, 0.97, 1.0])
    want = _column_power(q, p_rad, sigma)
    got = cmb.rescale_held_heating(q, p_rad, p_now, sigma)
    np.testing.assert_allclose(_column_power(got, p_now, sigma), want, rtol=1e-13)
    assert abs(_column_power(q, p_now, sigma)[0] / want[0] - 1.0) > 1e-2     # unscaled: 2 % off
    assert np.array_equal(np.asarray(got[2]), np.asarray(q[2]))               # same mass: unchanged
    # no radiation step yet (zero seed): used as held
    assert np.array_equal(np.asarray(cmb.rescale_held_heating(q, jnp.zeros(3), p_now, sigma)), np.asarray(q))


def _physics(rescale):
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="gray", rrtmgp=RRTMGPConfig(held_heating_mass_rescale=rescale)),
        convection=ConvectionConfig(scheme="none"), turbulence=TurbulenceConfig(scheme="none"),
        microphysics=MicrophysicsConfig(scheme="none"),
        gravity_wave_drag=GravityWaveDragConfig(scheme="none"))
    return cfg, make_physics(cfg, model_type="hydrostatic", dt=300.0), make_physics(
        cfg, model_type="hydrostatic", dt=300.0, need_rad=False)


@pytest.mark.parametrize("rescale", [True, False])
def test_held_step_closes_the_column_energy_budget_only_with_the_switch(rescale):
    """Through the real radiation step and held step: the held step's column
    heating equals the radiation step's with the switch, and misses it by the
    surface-pressure change without (the reverted form fails the closure)."""
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from tests.unit.test_diff_atmosphere_physics import make_hydrostatic_state
    state, grid, sigma = make_hydrostatic_state(4, 5), create_cubed_sphere(4), create_sigma_coordinate(5)
    cfg, full, held = _physics(rescale)
    for f in (full, held):
        f.set_time(80.0, 43200.0)
    ncol = int(np.prod(state.p_s.data.shape))
    ps0 = init_physics_state(ncol, state.T.data.shape[-1], cfg, dtype=state.T.data.dtype)
    assert (ps0.rad_heating_p_s is not None) == rescale
    t_rad, ps1 = full(state, grid, sigma, ps0)
    want = _column_power(t_rad.dT_dt.data.reshape(ncol, -1), state.p_s.data.reshape(-1), sigma)
    later = state._replace(p_s=state.p_s.replace(data=state.p_s.data * 1.01))
    t_held, ps2 = held(later, grid, sigma, ps1)
    got = _column_power(t_held.dT_dt.data.reshape(ncol, -1), later.p_s.data.reshape(-1), sigma)
    assert np.abs(want).max() > 1.0                                          # W/m2: radiation is on
    if rescale:
        np.testing.assert_allclose(got, want, rtol=1e-12)
        np.testing.assert_array_equal(np.asarray(ps2.rad_heating_p_s), np.asarray(ps1.rad_heating_p_s))
    else:
        np.testing.assert_allclose(got, 1.01 * want, rtol=1e-12)             # 1 % of the flux divergence created


def test_switch_reaches_the_solver_config_and_is_refused_where_unread():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    assert RRTMGPConfig().held_heating_mass_rescale is False
    assert rrtmgp_config_from_experiment(ExperimentConfig()).held_heating_mass_rescale is False
    assert rrtmgp_config_from_experiment(
        ExperimentConfig(rad_held_heating_mass_rescale=True)).held_heating_mass_rescale is True
    for kw, msg in ((dict(radiation="gray"), "rrtmg/rrtmgp"), (dict(radiation="rrtmg"), "native MPAS column")):
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(rad_held_heating_mass_rescale=True, **kw).validate_strict()
    p = build_arg_parser()
    on = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rad-held-heating-mass-rescale"]), p))
    off = build_config_from_args(_postprocess_args(p.parse_args(["--dataset", "analytical"]), p))
    assert (on.rad_held_heating_mass_rescale, off.rad_held_heating_mass_rescale) == (True, False)
