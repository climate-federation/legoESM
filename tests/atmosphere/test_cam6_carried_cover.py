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
    to 2e-5, which is what the scaling does to a cover limited by its ice (qi / qist_min)."""
    level = _levels(cam, cam["T_before"])
    q_s = thermo.saturation_specific_humidity_goff_gratch(cam["T"], cam["p_full"])
    ratio = constants.epsilon / (18.016 / 28.966)     # shr_const_mod.F90 molecular weights
    for scale, tol in ((1.0, 2e-4), (ratio, 2e-5)):
        q_v, q_i = scale * cam["q_v"], scale * cam["q_i"]
        cover, ramp = _cover(cam, troplev=level, q_v=q_v, q_i=q_i)
        np.testing.assert_allclose(cover, cam["aist"], rtol=0, atol=tol)
        np.testing.assert_allclose(jnp.maximum(jnp.minimum(q_v / q_s, 1.0), ramp),
                                   cam["qsatfac"], rtol=0, atol=tol)
    # the fixed curve of latitude is not CAM's tropopause: other layers take the stratosphere's
    _, ramp = _cover(cam, troplev=None)
    fixed = jnp.maximum(jnp.minimum(cam["q_v"] / q_s, 1.0), ramp)
    assert float(jnp.abs(fixed - cam["qsatfac"]).max()) > 0.1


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


def _lane(carried, monkeypatch, seen, radiation="rrtmgp", **clouds):
    """The physics step of the MPAS lane: convection, three sub-steps of CLUBB and MG2,
    radiation; spies on the cover handed to convection, on the tropopause found before
    each CLUBB call, on every ice cover computed and on the radiation's cloud call,
    which ends the step."""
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
    from legoesm.atmosphere.physics.turbulence import integration as ti
    from tests.atmosphere.microphysics.unit.test_cam6_activation_wiring import _moist_mg2_state

    real_aist, real_get = mi.cam6_ice_stratus_fraction, ci._get_convection_fn

    def aist(*a, **k):                   # a cover of its own for each sub-step
        out = jnp.full_like(real_aist(*a, **k), 0.3 + 0.1 * len(seen["aist"]))
        seen["aist"].append(np.asarray(out))
        seen["T_cover"].append(np.asarray(a[1]))
        seen["troplev"].append(None if k["troplev"] is None else np.asarray(k["troplev"]))
        return out

    def level(T, *a):                    # a level of its own for each sub-step
        seen["T_level"].append(np.asarray(T))
        return jnp.full(T.shape[0], len(seen["T_level"]))

    def get(cfg):
        name, fn, sc = real_get(cfg)

        def conv(**k):
            seen["cld_frac"].append(np.asarray(k["cld_frac"]))
            return fn(**k)
        return name, conv, sc

    def cloud(*a, **k):
        seen["radiation"].append(k["ice_stratus_fraction"])
        seen["snow"].append((k["q_snow_in"], k["q_snow"]))
        raise _Captured

    real_micro = mi.morrison_microphysics

    def micro(*a, **k):
        seen["into_mg2"].append(tuple(np.asarray(x) for x in (a[0], a[2].q_s, a[2].q_r)))
        return real_micro(*a, **k)

    monkeypatch.setattr(mi, "cam6_ice_stratus_fraction", aist)
    monkeypatch.setattr(mi, "morrison_microphysics", micro)
    monkeypatch.setattr(ci, "_get_convection_fn", get)
    monkeypatch.setattr(ri, "compute_cloud_properties", cloud)
    monkeypatch.setattr(ti, "cam_chem_tropopause_level", level)
    _, cfg = _mpas_physics(True)
    cloud_config = CloudConfig(scheme="cam6_clubb", cam6_carried_cover=carried, **clouds)
    cfg = cfg._replace(
        module_checkpoint=False,         # the spies read concrete values
        convection=ConvectionConfig(scheme="zhang_mcfarlane", zhang_mcfarlane=ZhangMcFarlaneConfig(
            land_fraction="none")),
        radiation=RadiationConfig(scheme=radiation, cloud_scheme="cam6_clubb",
                                  cloud_config=cloud_config, use_clubb_cloud_fraction=True,
                                  rrtmgp=RRTMGPConfig(include_clouds=True)))
    mesh, sigma, state = _moist_mg2_state()
    ps = init_physics_state(*state.T.data.shape, cfg)
    return make_physics(cfg, model_type="mpas", dt=600.0, cld_macmic_num_steps=3), mesh, sigma, state, ps, cloud_config


def _seen():
    return {k: [] for k in ("aist", "troplev", "T_level", "T_cover", "cld_frac", "radiation", "snow",
                            "into_mg2")}


def _total(liquid, ice, ps, cfg):
    deep = cam6_deep_convective_fraction(ps.conv_mass_flux_up, ps.conv_icwmr, cfg)
    return jnp.minimum(jnp.maximum(liquid, ice) + deep, 1.0), float(deep.max())


@pytest.mark.parametrize("carried", [True, False])
def test_the_step_hands_each_cover_to_its_reader(carried, monkeypatch):
    seen = _seen()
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
    assert len(seen["aist"]) == 3 and len(seen["cld_frac"]) == len(seen["radiation"]) == 1
    if carried:
        total, deepest = _total(liquid, ice, ps, cfg)
        assert deepest > 0.1
        np.testing.assert_array_equal(seen["cld_frac"][0], total)
        # radiation: the last sub-step's, not an earlier one's
        np.testing.assert_array_equal(np.asarray(seen["radiation"][0]), seen["aist"][2])
        # each cover: the level found before its own CLUBB call, the air after it
        assert [int(t[0]) for t in seen["troplev"]] == [1, 2, 3] and len(seen["T_level"]) == 3
        for before, after in zip(seen["T_level"], seen["T_cover"]):
            assert np.abs(before - after).max() > 0.0
    else:
        np.testing.assert_array_equal(seen["cld_frac"][0], liquid)
        assert seen["radiation"] == [None] and seen["troplev"] == [None] * 3
        assert seen["T_level"] == []


@pytest.mark.parametrize("on", [True, False])
def test_radiation_gets_the_snow_the_last_microphysics_started_from(on, monkeypatch):
    from legoesm.atmosphere.physics import combined
    seen, asked = _seen(), []

    def started_from(T, q_s, q_r, config):
        asked.append(tuple(np.asarray(x) for x in (T, q_s, q_r)))
        return jnp.full_like(q_s, 1.0e-6 * len(asked))           # a value of its own for each sub-step

    monkeypatch.setattr(combined, "mg2_snow_after_instant_changes", started_from)
    fn, mesh, sigma, state, ps, _ = _lane(True, monkeypatch, seen, cam6_snow_in_rad=on)
    cold = state.T.replace(data=state.T.data - 45.0)             # snow stays snow
    snow = cold.replace(data=jnp.full_like(cold.data, 1.0e-5), name="q_s")
    number = cold.replace(data=jnp.full_like(cold.data, 1.0e4), name="N_s")
    state = state._replace(T=cold, tracers={**state.tracers, "q_s": snow, "N_s": number})
    with pytest.raises(_Captured):
        fn(state, mesh, sigma, phys_state=ps)
    given, after = seen["snow"][0]
    if not on:
        assert given is None and not asked
        return
    np.testing.assert_array_equal(np.asarray(given), np.full(cold.data.shape, 3.0e-6))
    assert len(asked) == len(seen["into_mg2"]) == 3
    for mine, mg2s in zip(asked, seen["into_mg2"]):
        for x, y in zip(mine, mg2s):
            np.testing.assert_array_equal(np.maximum(x, 0.0), y)     # MG2's entry cuts at 0
    for x, y in ((asked[1][1], asked[2][1]), (asked[2][1], np.asarray(after))):
        assert np.abs(x - y).max() > 0.0                         # the snow does change from call to call


def test_the_next_step_rains_through_the_last_covers(monkeypatch):
    seen = _seen()
    fn, mesh, sigma, state, ps, cfg = _lane(True, monkeypatch, seen, radiation="none")
    _, after = fn(state, mesh, sigma, phys_state=ps)
    np.testing.assert_array_equal(after.ice_cloud_fraction, seen["aist"][2])
    flux = jnp.full_like(after.conv_mass_flux_up, 0.02)       # this state has no deep convection
    after = after._replace(conv_mass_flux_up=flux, conv_icwmr=jnp.full_like(after.conv_icwmr, 2.0e-4))
    fn(state, mesh, sigma, phys_state=after)
    total, deepest = _total(jnp.clip(after.cloud_fraction, 0.0, 1.0), after.ice_cloud_fraction, after, cfg)
    assert deepest > 0.1
    np.testing.assert_array_equal(seen["cld_frac"][1], total)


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
    for lane in ("spectral_pe", "hydrostatic"):
        with pytest.raises(ValueError, match="MPAS lane only"):
            make_microphysics_physics(MicrophysicsConfig(scheme="kessler"), lane, 600.0,
                                      cloud_config=CAM)
    with pytest.raises(ValueError, match="MPAS lane only"):
        make_convection_physics(ConvectionConfig(scheme="zhang_mcfarlane"), "hydrostatic", 600.0,
                                cloud_config=CAM)
    with pytest.raises(ValueError, match="nothing writes it"):
        make_microphysics_physics(MicrophysicsConfig(scheme="morrison"), "mpas", 600.0,
                                  cloud_config=CAM, relvar_from_clubb=True)
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="cloud_cam6_carried_cover=True needs"):
        ExperimentConfig(cloud_cam6_carried_cover=True).validate_strict()
