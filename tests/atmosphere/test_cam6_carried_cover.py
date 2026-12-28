"""Cloud covers as CAM6's physics buffer carries them (``cam6_carried_cover``).

Reference: columns of an unchanged CESM 2.1 run (cam_cesm2_1_rel_60) recorded around its
first CLUBB call, with the ice cover AIST and the saturation factor QSATFAC it left in the
physics buffer (scripts/validate/oracle/cam6_ice_cover/make_fixture.py).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants, thermo
from legoesm.atmosphere.physics.clouds.cloud_fraction import (
    cam6_deep_convective_fraction, cam6_ice_stratus_fraction, cam_chem_tropopause_level,
    compute_cloud_properties)
from legoesm.atmosphere.physics.clouds.config import CloudConfig

jax.config.update("jax_enable_x64", True)

FIX = os.path.join(os.path.dirname(__file__), "oracle_fixtures", "cam6_ice_cover.npz")
CAM = CloudConfig(scheme="cam6_clubb", cam6_saturation_curves="goff_gratch",
                  cam6_carried_cover=True)


@pytest.fixture(scope="module")
def cam():
    with np.load(FIX) as z:
        return {k: jnp.asarray(z[k]) for k in z.files}


def _cover(c, *, troplev, q_v=None, q_i=None):
    return cam6_ice_stratus_fraction(
        c["q_v"] if q_v is None else q_v, c["T"], c["p_full"], c["q_i"] if q_i is None else q_i,
        jnp.radians(c["lat"]), CAM, c["p_half"][:, :-1], trop_cloud_top_press=0.0,
        trop_cloud_taper_lnp_width=0.1, return_qsatfac=True, troplev=troplev)


def _levels(c, T):
    return cam_chem_tropopause_level(T, c["p_full"], c["p_half"], jnp.radians(c["lat"]))


def test_cover_and_factor_equal_the_original_on_its_own_columns(cam):
    """KNOWN DIFFERENCE: the codebase's ratio of gas constants is 1.5e-5 above CAM's, so
    the relative humidity is that much lower and the cover, whose slope is 10 at
    saturation, up to 1.5e-4.  With the water scaled by it the original's values follow
    to its single precision."""
    level = _levels(cam, cam["T_before"])
    q_s = thermo.saturation_specific_humidity_goff_gratch(cam["T"], cam["p_full"])
    ratio = constants.epsilon / (18.016 / 28.966)     # shr_const_mod.F90 molecular weights
    for scale, tol in ((1.0, 2e-4), (ratio, 5e-6)):
        q_v, q_i = scale * cam["q_v"], scale * cam["q_i"]
        cover, ramp = _cover(cam, troplev=level, q_v=q_v, q_i=q_i)
        np.testing.assert_allclose(cover, cam["aist"], rtol=0, atol=tol)
        np.testing.assert_allclose(jnp.maximum(jnp.minimum(q_v / q_s, 1.0), ramp),
                                   cam["qsatfac"], rtol=0, atol=tol)
    # the fixed curve of latitude is not CAM's tropopause: covers off by tenths
    fixed, _ = _cover(cam, troplev=None)
    assert float(jnp.abs(fixed - cam["aist"]).max()) > 0.1
    # known difference: our level comes from the state after CLUBB
    np.testing.assert_array_equal(_levels(cam, cam["T"]), level)


def test_cover_keeps_its_derivative_with_the_level_given(cam):
    level = _levels(cam, cam["T"])
    g = jax.grad(lambda s: jnp.sum(_cover(cam, troplev=level, q_v=s * cam["q_v"])[0]))(1.0)
    h = 1.0e-6
    fd = (jnp.sum(_cover(cam, troplev=level, q_v=(1 + h) * cam["q_v"])[0])
          - jnp.sum(_cover(cam, troplev=level, q_v=(1 - h) * cam["q_v"])[0])) / (2 * h)
    assert np.isfinite(g) and g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def _cloud_call(cam, config, **kw):
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    n, nlev = cam["T"].shape
    return compute_cloud_properties(
        cam["T"], cam["p_full"], cam["q_v"], cam["p_half"][:, 1:] - cam["p_half"][:, :-1],
        config, q_cloud=jnp.zeros((n, nlev)), q_ice=cam["q_i"],
        cloud_fraction_override=jnp.full((n, nlev), 0.05), lat=jnp.radians(cam["lat"]),
        p_half=cam["p_half"], clubb_config=CLUBBConfig(), **kw)


def test_radiation_takes_the_carried_cover_and_refuses_to_guess(cam):
    given = jnp.where(cam["q_i"] > 1.0e-9, 0.3, 0.0)
    out = _cloud_call(cam, CAM, ice_stratus_fraction=given)
    np.testing.assert_array_equal(out.cloud_fraction, jnp.maximum(0.05, given))
    with pytest.raises(ValueError, match="cam6_carried_cover"):
        _cloud_call(cam, CAM)
    with pytest.raises(ValueError, match="cam6_carried_cover"):
        _cloud_call(cam, CAM._replace(cam6_carried_cover=False), ice_stratus_fraction=given)


class _Captured(Exception):
    """Raised by the spy at the last call once it has its arguments."""


def _lane(carried, monkeypatch, seen):
    """One physics step of the MPAS lane: convection, two sub-steps of CLUBB and MG2,
    radiation; spies on the cover handed to convection, on every ice cover computed and
    on the radiation's cloud call, which ends the step."""
    import sys
    sys.path.insert(0, "tests/unit")
    from test_morrison_warm_rain_incloud import _mpas_physics

    from legoesm.atmosphere.physics.combined import make_physics
    from legoesm.atmosphere.physics.convection import integration as ci
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig, ZhangMcFarlaneConfig
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.radiation import integration as ri
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from tests.atmosphere.microphysics.unit.test_cam6_activation_wiring import _moist_mg2_state

    real_aist, real_get = mi.cam6_ice_stratus_fraction, ci._get_convection_fn

    def aist(*a, **k):                   # a cover of its own for each sub-step
        out = jnp.full_like(real_aist(*a, **k), 0.3 + 0.1 * len(seen["aist"]))
        seen["aist"].append(np.asarray(out))
        seen["troplev"].append(None if k["troplev"] is None else np.asarray(k["troplev"]))
        return out

    def get(cfg):
        name, fn, sc = real_get(cfg)

        def conv(**k):
            seen["cld_frac"].append(np.asarray(k["cld_frac"]))
            return fn(**k)
        return name, conv, sc

    def cloud(*a, **k):
        seen["radiation"].append(k["ice_stratus_fraction"])
        raise _Captured

    monkeypatch.setattr(mi, "cam6_ice_stratus_fraction", aist)
    monkeypatch.setattr(ci, "_get_convection_fn", get)
    monkeypatch.setattr(ri, "compute_cloud_properties", cloud)
    _, cfg = _mpas_physics(True)
    cloud_config = CloudConfig(scheme="cam6_clubb", cam6_carried_cover=carried)
    cfg = cfg._replace(
        module_checkpoint=False,         # the spies read concrete values
        convection=ConvectionConfig(scheme="zhang_mcfarlane", zhang_mcfarlane=ZhangMcFarlaneConfig(
            land_fraction="none")),
        radiation=RadiationConfig(scheme="rrtmgp", cloud_scheme="cam6_clubb",
                                  cloud_config=cloud_config, use_clubb_cloud_fraction=True,
                                  rrtmgp=RRTMGPConfig(include_clouds=True)))
    mesh, sigma, state = _moist_mg2_state()
    ps = init_physics_state(*state.T.data.shape, cfg)
    return make_physics(cfg, model_type="mpas", dt=600.0, cld_macmic_num_steps=2), mesh, sigma, state, ps, cloud_config


@pytest.mark.parametrize("carried", [True, False])
def test_the_step_hands_each_cover_to_its_reader(carried, monkeypatch):
    seen = {k: [] for k in ("aist", "troplev", "cld_frac", "radiation")}
    fn, mesh, sigma, state, ps, cfg = _lane(carried, monkeypatch, seen)
    shape = state.T.data.shape
    liquid, ice = jnp.full(shape, 0.2), jnp.linspace(0.0, 0.9, shape[1]) * jnp.ones(shape)
    flux, water = jnp.full((shape[0], shape[1] + 1), 0.02), jnp.full(shape, 2.0e-4)
    ps = ps._replace(cloud_fraction=liquid, conv_mass_flux_up=flux, conv_icwmr=water)
    assert (ps.ice_cloud_fraction is not None) == carried
    if carried:
        ps = ps._replace(ice_cloud_fraction=ice)
    with pytest.raises(_Captured):
        fn(state, mesh, sigma, phys_state=ps)
    assert len(seen["aist"]) == 2 and len(seen["cld_frac"]) == len(seen["radiation"]) == 1
    if carried:
        deep = cam6_deep_convective_fraction(flux, water, cfg)
        assert float(deep.max()) > 0.1
        np.testing.assert_array_equal(
            seen["cld_frac"][0], jnp.minimum(jnp.maximum(liquid, ice) + deep, 1.0))
        np.testing.assert_array_equal(np.asarray(seen["radiation"][0]), seen["aist"][1])
        assert all(t is not None for t in seen["troplev"])
    else:
        np.testing.assert_array_equal(seen["cld_frac"][0], liquid)
        assert seen["radiation"] == [None] and seen["troplev"] == [None, None]


def test_the_carry_goes_forward_and_only_where_it_is_read():
    from legoesm.atmosphere.physics.combined import PhysicsConfig
    from legoesm.atmosphere.physics.physics_state import init_physics_state, update_physics_state
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    assert init_physics_state(3, 4, PhysicsConfig()).ice_cloud_fraction is None
    ps = init_physics_state(3, 4, PhysicsConfig(radiation=RadiationConfig(cloud_config=CAM)))
    np.testing.assert_array_equal(ps.ice_cloud_fraction, np.zeros((3, 4)))
    ps = update_physics_state(ps, {"ice_cloud_fraction": jnp.full((3, 4), 0.4)})
    np.testing.assert_array_equal(update_physics_state(ps, {}).ice_cloud_fraction, np.full((3, 4), 0.4))


def test_lanes_without_the_carry_refuse_it():
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    with pytest.raises(ValueError, match="MPAS lane only"):
        make_convection_physics(ConvectionConfig(scheme="zhang_mcfarlane"), "hydrostatic", 600.0,
                                cloud_config=CAM)
    with pytest.raises(ValueError, match="nothing writes it"):
        make_microphysics_physics(MicrophysicsConfig(scheme="morrison"), "mpas", 600.0,
                                  cloud_config=CAM, relvar_from_clubb=True)
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="cloud_cam6_carried_cover=True needs"):
        ExperimentConfig(cloud_cam6_carried_cover=True).validate_strict()
