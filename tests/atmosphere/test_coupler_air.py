"""Air the surface laws read as CESM's coupler hands it over (``SurfaceLayerConfig.coupler_air``).

Reference: open-sea columns of an unchanged CESM 2.1 run (cam_cesm2_1_rel_60): the lowest
layer after the radiation of one step and the sea fluxes the next step received
(scripts/validate/oracle/cesm_coupler_air/make_fixture.py).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.integration import (
    make_turbulence_physics, materialize_sub_config)
from legoesm.core.bulk_flux import cesm_surface_humidity
from legoesm.core.field import Field
from legoesm.core.state import HydrostaticTendencies, MPASHydrostaticState
from legoesm.grids.vertical import make_cam6_l32_levels
from legoesm.grids.voronoi import reconstruct_cell_velocity
from tests.unit.test_tofd import advance, bare_config, native  # noqa: F401

jax.config.update("jax_enable_x64", True)

FIX = os.path.join(os.path.dirname(__file__), "oracle_fixtures", "cesm_coupler_air.npz")
AIR = ("u", "v", "T", "q_v", "p_s")


@pytest.fixture(scope="module")
def cam():
    with np.load(FIX) as z:
        return {k: jnp.asarray(z[k]) for k in z.files}


@pytest.fixture(autouse=True)
def _cam_heights_with_any_scheme(monkeypatch):
    """The surface laws belong to the lane, not to the scheme: Louis compiles in seconds."""
    from legoesm.atmosphere.physics.turbulence import integration
    monkeypatch.setattr(integration, "_require_height_form", lambda form, *a, **k: form)


def _turbulence(**surface):
    tc = materialize_sub_config(TurbulenceConfig(scheme="louis"))
    return tc._replace(louis=tc.louis._replace(surface=tc.louis.surface._replace(
        **{**dict(bulk_scheme="large_yeager_cesm", ocean_q_sfc_saline=True, coupler_air=True), **surface})))


def _fluxes(cam, held, surface="sea"):
    """Fluxes of the MPAS lane on columns holding the original's current air, up into the
    air, stress on the air (as CAM's wsx, wsy; the lane reports the stress on the surface)."""
    n, coord = cam["T_sea"].size, make_cam6_l32_levels()
    tc = _turbulence(**({"sea_ice_tile_law": "cice"} if surface == "ice" else {}))
    layer = lambda k: Field(jnp.broadcast_to(cam[k + "_now"][:, None], (n, 32)))  # noqa: E731
    state = MPASHydrostaticState(
        u=layer("u"), v=layer("v"), T=layer("T"), p_s=Field(cam["p_s_now"]),
        phis=Field(jnp.zeros(n)), tracers={"q_v": layer("q_v")})
    zero, one, cold = jnp.zeros(n), jnp.ones(n), jnp.minimum(cam["T_sea"], 270.0)
    forcing = {"T_sfc": cam["T_sea"], "T_sfc_ocean": cam["T_sea"],
               "shflx_land": zero, "lhflx_land": zero, "evap_land": zero}
    if surface == "ice":
        forcing.update(sea_ice_frac=0.7 * one, T_sfc_ice=cold - 8.0, T_sfc_water=271.35 * one)
    elif surface == "prescribed_land":
        forcing = {"T_sfc": cam["T_sea"], "T_sfc_land": cam["T_sea"] + 2.0, "T_sfc_nonland": cam["T_sea"],
                   "prescribed_land_z0_m": jnp.asarray(0.1), "prescribed_land_phase_width_K": jnp.asarray(1.0)}
    fn = make_turbulence_physics(tc, "mpas", 600.0, f_land=0.6 * one if "land" in surface else zero,
                                 height_form="cam_fv")
    ps = init_physics_state(n, 32, PhysicsConfig(turbulence=tc))._replace(surface_air=held)
    out = fn(state, None, coord, phys_state=ps, forcing=forcing)[0]
    return {**{k: getattr(out, k + "_sfc").data for k in ("shflx", "lhflx", "evap")},
            **{k: -getattr(out, k + "_sfc").data for k in ("taux", "tauy")}}


def _air(cam, tag):
    return jnp.stack([cam[f"{k}_{tag}"] for k in AIR], axis=-1)


def test_sea_fluxes_equal_the_originals(cam):
    ours = _fluxes(cam, _air(cam, "held"))
    for k in ours:
        np.testing.assert_allclose(ours[k], cam[k], rtol=5e-4, atol=1e-4 * float(jnp.abs(cam[k]).max()),
                                   err_msg=k)
    # the air entering the turbulence itself gives other fluxes
    now = _fluxes(cam, _air(cam, "now"))
    stress = lambda f: float(jnp.mean(jnp.hypot(f["taux"], f["tauy"])))  # noqa: E731
    assert stress(now) > 1.05 * stress(cam)


@pytest.mark.parametrize("surface", ["sea", "ice", "prescribed_land"])
def test_no_flux_depends_on_the_current_air(cam, surface):
    """Another wind, temperature, humidity and pressure in the column now: same fluxes, since
    every law reads the held air alone (its own fluxes differ from those of the current air)."""
    held = _air(cam, "held")
    other = {**cam, "u_now": 1.4 * cam["u_now"], "v_now": cam["v_now"] - 2.0, "T_now": cam["T_now"] + 3.0,
             "q_v_now": 0.7 * cam["q_v_now"], "p_s_now": 0.96 * cam["p_s_now"]}
    a, b = _fluxes(cam, held, surface), _fluxes(other, held, surface)
    for k in a:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-9, atol=1e-12, err_msg=k)
    now = _fluxes(cam, _air(cam, "now"), surface)
    assert float(jnp.abs(now["lhflx"] - a["lhflx"]).max()) > 1.0


def test_ice_takes_cices_humidity(cam, monkeypatch):
    from legoesm.atmosphere.physics.turbulence import integration
    asked = []
    monkeypatch.setattr(integration, "cesm_surface_humidity", lambda T, rho, *, ice=False: (
        asked.append((ice, float(T.max()))), cesm_surface_humidity(T, rho, ice=ice))[1])
    _fluxes(cam, _air(cam, "held"), "ice")
    assert [T for ice, T in asked if ice] == [262.0] and any(not ice for ice, _ in asked)


def test_without_a_step_before_the_current_air_is_read(cam):
    first, now = _fluxes(cam, jnp.zeros((cam["T_sea"].size, 5))), _fluxes(cam, _air(cam, "now"))
    for k in first:
        np.testing.assert_array_equal(first[k], now[k], err_msg=k)


def test_fluxes_keep_their_derivative_with_the_held_air(cam):
    held = _air(cam, "held")
    total = lambda a: jnp.sum(_fluxes(cam, a)["lhflx"])  # noqa: E731
    g = jax.grad(total)(held)
    step = jnp.zeros_like(held).at[:, 3].set(1.0e-8)
    np.testing.assert_allclose(jnp.sum(g[:, 3]) * 2.0e-8, total(held + step) - total(held - step), rtol=1e-5)
    assert np.all(np.isfinite(g)) and np.all(np.any(np.asarray(g) != 0.0, axis=0))


def test_surface_humidities_are_cesms():
    np.testing.assert_allclose(cesm_surface_humidity(300.0, 1.2), 0.98 * 640380.0 * np.exp(-5107.4 / 300.0) / 1.2,
                               rtol=1e-14)
    np.testing.assert_allclose(cesm_surface_humidity(250.0, 1.4, ice=True),
                               11637800.0 * np.exp(-5897.8 / 250.0) / 1.4, rtol=1e-14)


def _tendency(st, du=0.0, heat=0.0):
    return HydrostaticTendencies(
        du_dt=st.u.replace(data=jnp.zeros_like(st.u.data) + du),
        dT_dt=st.T.replace(data=jnp.zeros_like(st.T.data) + heat),
        dp_s_dt=st.p_s.replace(data=jnp.zeros_like(st.p_s.data)),
        dphis_dt=st.phis.replace(data=jnp.zeros_like(st.phis.data)))


def _step(native, monkeypatch, turbulence, drag, dt, need_rad=True):  # noqa: F811
    """The sequential step with stand-ins for turbulence (twice), radiation (0.002 K/s) and
    gravity waves; the form drag is the real one.  Returns it with a state and a memory."""
    import legoesm.atmosphere.physics.combined as combined
    from legoesm.atmosphere.physics.gravity_wave_drag import GravityWaveDragConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    mesh, sig, s = native
    s = s._replace(tracers={"q_v": s.T.replace(data=jnp.full(s.T.data.shape, 3.0e-3))})
    monkeypatch.setattr(combined, "make_turbulence_physics", lambda *a, **k: turbulence)
    monkeypatch.setattr(combined, "make_radiation_physics",
                        lambda *a, **k: lambda st, grid, sc: _tendency(st, heat=0.002))
    monkeypatch.setattr(combined, "make_gwd_physics", lambda *a, **k: drag)
    cfg = bare_config()._replace(
        tofd_beljaars=True, radiation=RadiationConfig(scheme="gray"),
        gravity_wave_drag=GravityWaveDragConfig(scheme="rayleigh"), turbulence=_turbulence(),
        module_checkpoint=False)             # the spies read concrete inputs
    n, nlev = s.T.data.shape
    ps = init_physics_state(n, nlev, cfg)._replace(
        rad_heating=jnp.full((n, nlev), 0.002), surface_air=jnp.arange(5.0 * n).reshape(n, 5))
    fn = make_physics(cfg, model_type="mpas", dt=dt, need_rad=need_rad, cld_macmic_num_steps=2,
                      surface_bulk_coeffs=None)
    return (lambda state, memory: fn(state, mesh, sig, phys_state=memory)), s, ps


@pytest.mark.parametrize("held_radiation", [False, True])
def test_the_surface_gets_the_air_between_radiation_and_the_drags(native, monkeypatch, held_radiation):  # noqa: F811
    from legoesm.atmosphere.physics.tofd import make_tofd_physics
    mesh, sig, _ = native
    dt, seen, read = 120.0, {}, []

    def turbulence(st, grid, sc, phys_state=None):
        read.append(np.asarray(phys_state.surface_air))
        return _tendency(st, du=-0.001), None

    def drag(st, grid, sc, phys_state=None):
        seen["drag"] = st
        return _tendency(st), None

    step, s, ps = _step(native, monkeypatch, turbulence, drag, dt, need_rad=not held_radiation)
    n, before = s.T.data.shape[0], ps.surface_air
    got, out = step(s, ps)
    assert len(read) == 2                    # both sub-steps read the step before
    for a in read:
        np.testing.assert_array_equal(a, before)
    warmed = s._replace(u=s.u.replace(data=s.u.data - dt * 0.001),
                        T=s.T.replace(data=s.T.data + dt * 0.002))
    u, v = reconstruct_cell_velocity(warmed.u.data[:, -1], mesh)
    np.testing.assert_allclose(out.surface_air, jnp.stack(
        [u, v, warmed.T.data[:, -1], jnp.full(n, 3.0e-3), s.p_s.data], axis=-1), rtol=1e-12, atol=1e-14)
    form_drag = make_tofd_physics(dt)(warmed, mesh, sig)
    np.testing.assert_allclose(got.du_dt.data, -0.001 + form_drag.du_dt.data, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(seen["drag"].u.data, advance(warmed, form_drag, dt).u.data, rtol=1e-12)


def test_the_next_step_keeps_its_derivative_through_the_store(native, monkeypatch):  # noqa: F811
    """Two steps, the second from an unchanged state: what it does depends on the first one's
    state through the stored air alone.  A detached or misplaced store fails."""
    def law(st, grid, sc, phys_state=None):
        a = phys_state.surface_air
        return _tendency(st, heat=1.0e-6 * (a[:, 0] ** 2 + a[:, 1] + a[:, 2] ** 2 + 1.0e4 * a[:, 3]
                                            + 1.0e-3 * a[:, 4])[:, None]), None
    step, s, ps = _step(native, monkeypatch, law, lambda st, grid, sc, phys_state=None: (_tendency(st), None), 120.0)
    rng = np.random.default_rng(1)
    w = jnp.asarray(rng.normal(size=s.T.data.shape))
    way = {k: scale * jnp.asarray(rng.normal(size=x.shape)) for k, scale, x in (
        ("u", 1.0, s.u.data), ("T", 1.0, s.T.data), ("q_v", 1.0e-4, s.T.data), ("p_s", 100.0, s.p_s.data))}

    def after(h, k):
        d = {j: h * v if j == k else 0.0 * v for j, v in way.items()}
        first = s._replace(u=s.u.replace(data=s.u.data + d["u"]), T=s.T.replace(data=s.T.data + d["T"]),
                           p_s=s.p_s.replace(data=s.p_s.data + d["p_s"]),
                           tracers={"q_v": s.T.replace(data=s.tracers["q_v"].data + d["q_v"])})
        return jnp.sum(w * step(s, step(first, ps)[1])[0].dT_dt.data)
    for k in way:
        g = jax.grad(after)(0.0, k)
        assert abs(g) > 1.0e-9, k
        np.testing.assert_allclose(g, (after(1.0e-3, k) - after(-1.0e-3, k)) / 2.0e-3, rtol=1e-6, err_msg=k)


def test_lanes_that_cannot_hold_the_air_refuse_it(cam):
    cfg = PhysicsConfig(turbulence=_turbulence())
    for kw in (dict(model_type="mpas", cld_macmic_num_steps=1),
               dict(model_type="hydrostatic", cld_macmic_num_steps=3)):
        with pytest.raises(ValueError, match="surface_coupler_air"):
            make_physics(cfg, dt=1800.0, **kw)
    with pytest.raises(NotImplementedError, match="coupler_air"):
        make_turbulence_physics(_turbulence(), "hydrostatic", 600.0)
    # fluxes solved inside the turbulence kernel would not read it
    n, coord = cam["T_sea"].size, make_cam6_l32_levels()
    state = MPASHydrostaticState(
        u=Field(jnp.ones((n, 32))), v=Field(jnp.ones((n, 32))), T=Field(jnp.full((n, 32), 280.0)),
        p_s=Field(jnp.full(n, 1.0e5)), phis=Field(jnp.zeros(n)), tracers={"q_v": Field(jnp.full((n, 32), 1e-3))})
    with pytest.raises(ValueError, match="coupler_air"):
        make_turbulence_physics(_turbulence(), "mpas", 600.0, f_land=jnp.zeros(n), height_form="cam_fv")(
            state, None, coord, phys_state=init_physics_state(n, 32, cfg), forcing={"T_sfc": cam["T_sea"]})
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="surface_coupler_air=True needs"):
        ExperimentConfig(surface_coupler_air=True).validate_strict()
