"""Spectral NH core: total energy closes every step, level by level where the
loss is (``conserve_energy``), the angular momentum about the planet's axis with it
(``conserve_momentum``), and heat moves in flux form."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants as c
from legoesm.atmosphere.dynamics.gcm import spectral_nh as nh
from legoesm.grids.gaussian import (
    create_gaussian_grid, sh_analysis_3d, sh_synthesis_3d, uv_from_vordiv_3d)

SPONGE = {"sponge_coeff": 0.02, "sponge_width": 15000.0, "hyperdiff_coeff": 2.0e15}
FILTER = {"sound_damping": 0.1}
WS_RK3 = {"outer_integrator": "ws_rk3", **FILTER}


def _setup(h=0.0, wet=False, nlev=12, **cfg):
    """20 m/s over a mountain of height ``h``, warm and moist blobs in the flow."""
    grid = create_gaussian_grid(10)
    s, hc, tm = nh.dcmip25_tc1_init_spectral(grid, n_levels=nlev, params={
        "mountain_height": h, "mountain_halfwidth": 2.0e6})
    model = nh.SpectralCompressibleEulerModel(
        grid, hc, tm, nh.SpectralNHConfig(**{
            "sponge_coeff": 0.0, "n_acoustic_substeps": 6, "condensate_slots": (1,), **cfg}))
    g = model.grid
    lat, lon = g.lat2d[..., None], g.lon2d[..., None]
    x = jnp.sin(jnp.pi * hc.z_full / hc.H)
    blob = jnp.cos(lat) * jnp.sin(lon) * x
    s = s._replace(theta_prime_hat=s.theta_prime_hat.replace(
        data=s.theta_prime_hat.data + sh_analysis_3d(g, 3.0 * blob)))
    if wet:
        jrho = tm.jacobian[..., None] * hc.rho_ref + sh_synthesis_3d(g, s.jrho_prime_hat.data)
        q = jnp.stack([1e-2 + 5e-3 * blob, 1e-3 + 5e-4 * blob], -1) * jrho[..., None]
        s = s._replace(tracers_hat=s.tracers_hat.replace(data=sh_analysis_3d(
            g, q.reshape(*blob.shape[:2], -1)).reshape(-1, nlev, 2)))
    return model, model._apply_state_truncation(s)


def _energy(model, s):
    """``J rho (c_v T_rho + K + g z) dz dA`` [J] per cell, from the definition."""
    g, hc, tm = model.grid, model.height_coord, model.terrain_metric
    f = lambda x: np.asarray(sh_synthesis_3d(g, x))  # noqa: E731
    jac = np.asarray(tm.jacobian)[..., None]
    jrho = jac * np.asarray(hc.rho_ref) + f(s.jrho_prime_hat.data)
    theta = np.asarray(hc.theta_ref) + f(s.theta_prime_hat.data)
    if s.tracers_hat.data.shape[-1] == 2:
        rq = f(s.tracers_hat.data.reshape(g.n_sh, -1)).reshape(*theta.shape, 2)
        q = rq / jrho[..., None]
        theta = theta * (1.0 + (c.R_v / c.R_d - 1.0) * q[..., 0] - q[..., 1])
    T = theta * (c.R_d * jrho / jac * theta / c.p_ref) ** (c.R_d / c.c_vd)
    u, v = (np.asarray(x) / np.asarray(g.cos_lat)[:, None, None]
            for x in uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data))
    w = f(s.w_hat.data)
    k = 0.5 * (u ** 2 + v ** 2) + 0.25 * (w[..., 1:] ** 2 + w[..., :-1] ** 2)
    return (jrho * (c.c_vd * T + k + c.g * np.asarray(tm.z_full_3d))
            * np.asarray(hc.dz) * np.asarray(g.grid_area)[..., None])


def _change(model, a, b):
    ea = _energy(model, a)
    return float((_energy(model, b) - ea).sum() / ea.sum())


def _run(model, s, steps=10, dt=10.0, **kw):
    for _ in range(steps):
        s = model.step(s, dt, **kw)
    return s


def _momentum(model, s, axis=(0.0, 0.0, 1.0)):
    """Angular momentum about ``axis`` over the radius [kg m/s], the push of the
    ground on it [N] and the air [kg] by which they are a mean wind, from the
    definition: ``r x (v + Omega x r)`` and ``-p_s grad(h)``."""
    g, hc, tm = model.grid, model.height_coord, model.terrain_metric
    lat, lon = np.asarray(g.lat2d), np.asarray(g.lon2d)
    f = lambda x: np.asarray(sh_synthesis_3d(g, x))  # noqa: E731
    east = np.stack([-np.sin(lon), np.cos(lon), 0.0 * lon])
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    turn = np.cross(np.asarray(axis)[:, None, None], r, axisa=0, axisb=0, axisc=0)
    te, tn = (turn * east).sum(0), (turn * north).sum(0)
    u, v = (np.asarray(x) / np.asarray(g.cos_lat)[:, None, None]
            for x in uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data))
    speed = float(g.radius) * c.Omega
    jac = np.asarray(tm.jacobian)[..., None]
    jrho = jac * np.asarray(hc.rho_ref) + f(s.jrho_prime_hat.data)
    area = np.asarray(g.grid_area)
    dm = jrho * np.asarray(hc.dz) * area[..., None]
    arm2 = (te ** 2 + tn ** 2)[..., None]
    wind = (dm * (te[..., None] * u + tn[..., None] * v + speed * arm2)).sum()
    theta = np.asarray(hc.theta_ref) + f(s.theta_prime_hat.data)
    if s.tracers_hat.data.shape[-1] == 2:
        q = f(s.tracers_hat.data.reshape(g.n_sh, -1)).reshape(*theta.shape, 2) / jrho[..., None]
        theta = theta * (1.0 + (c.R_v / c.R_d - 1.0) * q[..., 0] - q[..., 1])
    p = c.p_ref * (c.R_d * jrho / jac * theta / c.p_ref)[..., -1] ** (c.c_pd / c.c_vd)
    p = p * np.exp(0.5 * c.g * jrho[..., -1] * float(hc.dz[-1]) / p)
    dh = [np.asarray(x)[..., 0] for x in nh._terrain_gradient(g, tm)]
    p_rest = c.p_ref * (c.R_d * np.asarray(hc.rho_ref * hc.theta_ref) / c.p_ref)[..., -1] ** (
        c.c_pd / c.c_vd)
    p_rest = p_rest * np.exp(0.5 * c.g * (jac * np.asarray(hc.rho_ref))[..., -1]
                             * float(hc.dz[-1]) / p_rest)
    return wind, -((p - p_rest) * (te * dh[0] + tn * dh[1]) * area).sum(), (dm * arm2).sum()


@pytest.mark.parametrize("h,wet,cfg", [
    (0.0, False, {}), (1000.0, True, {}), (1000.0, False, {"semi_implicit_acoustic": True}),
    (0.0, True, {"substep_horizontal_acoustic": False}),
    (1000.0, False, {"conserve_energy": False}),
    (0.0, True, WS_RK3), (0.0, False, FILTER)])
def test_angular_momentum_closes(h, wet, cfg):
    """Mean wind after 10 steps, less the push of the mountain, and the size of what
    the scheme loses without the return.  The step takes the push before the heat
    that closes the energy, this sum after it: 3e-11 to 6e-11 m/s over the mountain,
    4e-14 without that heat."""
    off = {}
    for on in (True, False):
        model, s = _setup(h, wet, **{**SPONGE, **cfg, "conserve_momentum": on})
        (start, _, air), push = _momentum(model, s), 0.0
        for _ in range(10):
            before = _momentum(model, s)
            s = model.step(s, 10.0)
            push += 5.0 * (before[1] + _momentum(model, s)[1])
        off[on] = abs(_momentum(model, s)[0] - start - push) / air
    print("m/s:", off)
    assert (h == 0.0) == (push == 0.0)
    assert off[False] > 1e-9, off               # the loss is there without it
    heated = h > 0.0 and model.config.conserve_energy
    assert off[True] < (1e-10 if heated else 1e-12), off


def test_momentum_of_the_physics_is_kept_and_of_a_tilted_planet():
    """A uniform push of the physics arrives in full; the axis is that of ``f``."""
    tilt = (0.6, 0.0, 0.8)
    model, s = _setup(**SPONGE)
    g = model.grid
    f = 2.0 * c.Omega * (tilt[0] * jnp.cos(g.lat2d) * jnp.cos(g.lon2d) + tilt[2] * jnp.sin(g.lat2d))
    model = nh.SpectralCompressibleEulerModel(
        g._replace(f=f), model.height_coord, model.terrain_metric, model.config)
    spin = sh_analysis_3d(g, (f / c.Omega / g.radius)[..., None])       # 1 m/s about the axis

    def push(x, *_):
        z = jax.tree.map(jnp.zeros_like, x)
        return z._replace(vor_hat=z.vor_hat.replace(data=1e-4 * spin + z.vor_hat.data))

    end = _run(model, s, 5, physics_fn=nh.tag_tracer_tendency_encoding(push))
    before = _momentum(model, s, tilt)
    gained = (_momentum(model, end, tilt)[0] - before[0]) / before[2]
    np.testing.assert_allclose(gained, 5 * 10.0 * 1e-4, rtol=1e-6)


def test_the_heat_counts_the_rotation_as_it_is_stored():
    """Three coefficients per level hold a rotation about any axis and round on their
    own: the wind of what was stored, from the core's patterns and from the transform."""
    model, s = _setup()
    g = model.grid
    noise = np.random.default_rng(0).standard_normal((2, g.n_sh, 12))
    d = jnp.asarray(noise[0] + 1j * noise[1] * (np.asarray(g.ms) != 0)[:, None]
                    ) * (g.ls == 1)[:, None]
    for x, y in zip(model._rotation_wind(d), uv_from_vordiv_3d(g, d, jnp.zeros_like(d))):
        np.testing.assert_allclose(x, y / g.cos_lat[:, None, None], rtol=0,
                                   atol=1e-13 * float(jnp.max(jnp.abs(x))))


def test_float32_keeps_momentum_and_energy_on_a_tilted_planet():
    """Measured in float64 on the stored states: without what each level hands to the
    next, 1e-7 m/s and more a step.  The wind blows about an axis of its own at 60 m/s
    and the air is a tenth denser where that axis meets the planet's."""
    tilt = (0.6, 0.0, 0.8)
    wide, s = _setup(**SPONGE)
    g64 = wide.grid
    f = 2.0 * c.Omega * (tilt[0] * jnp.cos(g64.lat2d) * jnp.cos(g64.lon2d)
                         + tilt[2] * jnp.sin(g64.lat2d))
    g32 = create_gaussian_grid(10, run_dtype=jnp.float32)
    model = nh.SpectralCompressibleEulerModel(
        g32._replace(f=f.astype(jnp.float32)), wide.height_coord, wide.terrain_metric,
        wide.config)
    r_x = (jnp.cos(g64.lat2d) * jnp.cos(g64.lon2d))[..., None]
    s = s._replace(
        vor_hat=s.vor_hat.replace(data=s.vor_hat.data + sh_analysis_3d(
            g64, 2.0 * 60.0 / g64.radius * r_x)),
        jrho_prime_hat=s.jrho_prime_hat.replace(data=s.jrho_prime_hat.data + sh_analysis_3d(
            g64, 0.1 * r_x ** 2 * jnp.linspace(-1.0, 1.0, 12) * wide.height_coord.rho_ref)))
    s = jax.tree.map(lambda x: x.astype(
        jnp.complex64 if jnp.iscomplexobj(x) else jnp.float32), s)

    def fp64(x):
        return jax.tree.map(lambda y: y.astype(
            jnp.complex128 if jnp.iscomplexobj(y) else jnp.float64), x)
    end = _run(model, s, 10)
    assert end.vor_hat.data.dtype == jnp.complex64
    a, b = (_momentum(wide, fp64(x), tilt) for x in (s, end))
    drift, energy = abs(b[0] - a[0]) / a[2], abs(_change(wide, fp64(s), fp64(end)))
    print("m/s %.2e, energy %.2e" % (drift, energy))
    assert drift < 5e-8
    assert energy < 1e-9


def test_the_momentum_return_is_differentiable():
    model, s = _setup(1000.0)

    def turned(a):
        x = s._replace(theta_prime_hat=s.theta_prime_hat.replace(data=a * s.theta_prime_hat.data))
        return 1e6 * jnp.real(model.step(x, 10.0).vor_hat.data
                              - without.step(x, 10.0).vor_hat.data).sum()
    without = _setup(1000.0, conserve_momentum=False)[0]
    assert float(jax.grad(turned)(1.0)) != 0.0
    check_grads(turned, (1.0,), order=1, modes=["fwd", "rev"], rtol=1e-4, eps=1e-3)


@pytest.mark.parametrize("wet", [False, True])
@pytest.mark.parametrize("h", [0.0, 1000.0])
@pytest.mark.parametrize("cfg", [
    {}, {"semi_implicit_acoustic": True}, {**SPONGE, "sponge_w_only": False},
    {"semi_implicit_acoustic": True, "substep_horizontal_acoustic": False},
    WS_RK3, FILTER])
def test_energy_closes(h, wet, cfg):
    rel = {}
    for on in (True, False):
        model, s = _setup(h, wet, **{**SPONGE, **cfg, "conserve_energy": on})
        rel[on] = abs(_change(model, s, _run(model, s)))
    assert rel[False] > 1e-9, rel               # the leak is there without it
    assert rel[True] < 2e-14, rel


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_vertical_heat_transport_conserves_heat(semi_implicit):
    """Column sum of J rho theta over an acoustic step, end levels included."""
    model, _ = _setup()
    hc, tm = model.height_coord, model.terrain_metric
    noise = np.random.default_rng(1).standard_normal
    shape = (*tm.jacobian.shape, 12)
    w = jnp.pad(jnp.asarray(noise((*shape[:2], 11))), ((0, 0), (0, 0), (1, 1)))
    th, rho = jnp.asarray(noise(shape)), 1e-3 * hc.rho_ref * noise(shape)
    kernel = (nh._acoustic_substeps_grid_semi_implicit if semi_implicit
              else nh._acoustic_substeps_grid)
    _, th1, rho1 = kernel(w, th, rho, 1.0, 5, hc, tm, model.config)
    heat = [((hc.rho_ref + r) * (hc.theta_ref + t) * hc.dz) for r, t in (
        (rho, th), (rho1, th1))]
    assert float(jnp.max(jnp.abs(th1 - th)[..., (0, -1)])) > 1e-3   # they move
    np.testing.assert_allclose(heat[1].sum(-1), heat[0].sum(-1), rtol=1e-14)


SOURCES = {"heat": "theta_prime_hat", "air": "jrho_prime_hat",
           "wind": "vor_hat", "water": "tracers_hat"}


@pytest.mark.parametrize("name", SOURCES)
def test_physics_work_is_kept(name):
    """Reference: the source applied alone to the start state."""
    model, s = _setup(1000.0, wet=True)
    field = SOURCES[name]

    def source(x):
        z = jax.tree.map(jnp.zeros_like, x)
        d = getattr(x, field).data
        if name == "wind":
            d = 1e-4 * d
        else:                                   # K/s, kg/m^3/s
            d = jnp.zeros_like(d).at[0].set({"heat": 1e-3, "air": 1e-7, "water": 1e-8}[name])
        return z._replace(**{field: getattr(z, field).replace(data=d)})

    physics = nh.tag_tracer_tendency_encoding(lambda x, *_: source(x))
    alone = jax.tree.map(lambda a, b: a + 10.0 * b, s, source(s))
    expect = _change(model, s, alone)
    assert abs(expect) > 1e-10
    np.testing.assert_allclose(
        _change(model, s, _run(model, s, 1, physics_fn=physics)), expect, rtol=1e-2)


def test_ws_rk3_keeps_the_physics_of_its_last_stage():
    """Only the last of its stages reaches the end of the step: a source that acts
    in that one alone (as the state-dependent part of any physics does) counts in
    full, with the weights of ssp_rk3 for 2/3."""
    model, s = _setup(**WS_RK3)
    zero, stages = jax.tree.map(jnp.zeros_like, s), []

    def source(*_):
        stages.append(len(stages))
        on = float(stages[-1] == 2)
        return zero._replace(
            theta_prime_hat=zero.theta_prime_hat.replace(
                data=zero.theta_prime_hat.data.at[0].set(1e-3 * on)),       # K/s
            vor_hat=zero.vor_hat.replace(data=1e-3 * on * model._spins[0][:, None, 2]
                                         + zero.vor_hat.data))              # m/s^2

    end = model.step(s, 10.0, physics_fn=nh.tag_tracer_tendency_encoding(source))
    assert stages == [0, 1, 2]
    stages[:] = [0, 1]                      # the source of the last stage, alone
    alone = jax.tree.map(lambda a, b: a + 10.0 * b, s, source())
    expect = _change(model, s, alone)
    assert abs(expect) > 1e-10
    np.testing.assert_allclose(_change(model, s, end), expect, rtol=1e-2)
    turned = [_momentum(model, x)[0] - _momentum(model, s)[0] for x in (end, alone)]
    assert abs(turned[1]) > 0.0
    np.testing.assert_allclose(*turned, rtol=1e-6)


def _heating_linear_in_w(nlev=12, planted=None, **cfg):
    """Largest part [K/day] of one step's closing heat that changes sign with a
    slow wave of vertical wind in air at rest."""
    model, s = _setup(wet=True, nlev=nlev, **cfg)
    off, _ = _setup(wet=True, nlev=nlev, conserve_energy=False, **cfg)
    s = jax.tree.map(jnp.zeros_like, s)
    g, hc = model.grid, model.height_coord
    qv = jnp.linspace(1e-3, 2e-2, nlev)       # and the condensate that cancels
    q = jnp.stack([qv, (c.R_v / c.R_d - 1.0) * qv], -1)         # its buoyancy
    q = jnp.broadcast_to(q * hc.rho_ref[:, None], (*g.lat2d.shape, nlev, 2))
    s = s._replace(tracers_hat=s.tracers_hat.replace(data=sh_analysis_3d(
        g, q.reshape(*g.lat2d.shape, -1)).reshape(-1, nlev, 2)))
    w = 0.01 * (jnp.cos(g.lat2d) * jnp.sin(g.lon2d))[..., None] * jnp.sin(
        jnp.pi * hc.z_half / hc.H)

    def heat(sign):
        x = s._replace(w_hat=s.w_hat.replace(data=sh_analysis_3d(g, sign * w)))
        end = off.step(x, 6.0)
        with pytest.MonkeyPatch.context() as m:
            if planted:
                m.setattr(nh, *planted)
            closed = nh.SpectralCompressibleEulerModel(
                g, hc, model.terrain_metric, model.config).step(x, 6.0)
        return np.asarray(sh_synthesis_3d(
            g, closed.theta_prime_hat.data - end.theta_prime_hat.data))

    return np.abs(heat(1.0) - heat(-1.0)).max() / 2.0 / 6.0 * 86400.0


def test_no_flux_error_heats_a_cell():
    """Kinetic energy is quadratic in ``w``; a mismatch between the budget's
    height and enthalpy fluxes (1e5 J/kg) and those that moved the mass is linear.
    What is left is the reference column's: its exner steps balance gravity to
    second order in the level spacing."""
    real = nh._stage_energy_outflow
    planted = ("_stage_energy_outflow", lambda parts, across, up, *a: real(
        parts, across, 1.01 * up, *a))
    coarse, fine = _heating_linear_in_w(), _heating_linear_in_w(24)
    wrong = _heating_linear_in_w(planted=planted)
    print("K/day: %.2e, 24 levels %.2e, planted %.2e" % (coarse, fine, wrong))
    assert coarse < 0.2 * wrong
    assert fine < 0.4 * coarse


def test_ws_rk3_heats_no_cell_by_its_stage_weights():
    """The fluxes of its last stage are the ones that moved the air and the heat."""
    ws = _heating_linear_in_w(**WS_RK3)
    wrong = _heating_linear_in_w(**WS_RK3, planted=(
        "STAGE_WEIGHTS", {"ws_rk3": nh.STAGE_WEIGHTS["ssp_rk3"]}))
    print("K/day: %.2e, weights of ssp_rk3 %.2e" % (ws, wrong))    # 0.29, 2.5
    assert ws < 0.2 * wrong


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_heat_flux_is_the_one_each_sound_step_moved(semi_implicit):
    """Sum over the substeps of flux x theta x exner, across reversals of the
    flux, where the summed flux times one theta is wrong."""
    model, _ = _setup()
    hc, tm = model.height_coord, model.terrain_metric
    noise = np.random.default_rng(1).standard_normal
    shape = (*tm.jacobian.shape, 12)
    now = (jnp.zeros((*shape[:2], 13)), jnp.asarray(noise(shape)),
           1e-3 * hc.rho_ref * noise(shape))
    kernel = (nh._acoustic_substeps_grid_semi_implicit if semi_implicit
              else nh._acoustic_substeps_grid)
    got = kernel(*now, 3.0, 12, hc, tm, model.config,
                 return_mass_flux=True, return_heat_flux=True)[2]
    expect, first, fluxes = 0.0, None, []
    for _ in range(12):
        theta, rho = hc.theta_ref + now[1], hc.rho_ref + now[2]
        face = 0.25 * (theta[..., 1:] + theta[..., :-1]) * sum(
            (c.R_d * r * t / c.p_ref) ** (c.R_d / c.c_vd) for r, t in (
                (rho[..., 1:], theta[..., 1:]), (rho[..., :-1], theta[..., :-1])))
        first = face if first is None else first
        now, flux = kernel(*now, 3.0, 1, hc, tm, model.config, return_mass_flux=True)
        fluxes.append(flux[..., 1:-1])
        expect = expect + flux[..., 1:-1] * face
    size = float(jnp.max(jnp.abs(expect)))
    np.testing.assert_allclose(got[..., 1:-1], expect, atol=1e-6 * size)
    assert float(jnp.max(jnp.abs(sum(fluxes) * first - expect))) > 1e-4 * size
    assert np.mean(np.min(fluxes, 0) * np.max(fluxes, 0) < 0.0) > 0.5


def test_energy_closes_across_a_real_mass_correction():
    model, s = _setup(1000.0, wet=True, fix_mass=True, anchor_mass_to_initial=True)
    dry = model.compute_dry_mass(s)
    model.set_target_mass(dry * (1.0 + 1e-4))
    out = model.step(s, 10.0)
    assert abs(float(model.compute_dry_mass(out) / dry) - 1.0 - 1e-4) < 1e-12
    assert abs(_change(model, s, out)) < 1e-14


def test_energy_closes_across_the_cut_of_the_start_state():
    """A wind above the active band is cut on entry: its energy is heat."""
    model, s = _setup()
    high = int(np.argmax(np.where(np.asarray(model.grid.ms) == 0,
                                  np.asarray(model.grid.ls), -1)))
    assert model._dealias_state[high] == 0.0
    s = s._replace(vor_hat=s.vor_hat.replace(
        data=s.vor_hat.data.at[high].add(2e-5)))
    lost = _energy(model, s).sum() - _energy(model, model._apply_state_truncation(s)).sum()
    assert lost / _energy(model, s).sum() > 1e-6
    assert abs(_change(model, s, model.step(s, 10.0))) < 1e-14


def test_rest_stays_at_rest():
    model, s = _setup(wet=False)
    rest = nh.nh_rest_state_spectral(model.grid, model.height_coord)
    out = model.step(rest, 10.0)
    assert float(jnp.max(jnp.abs(out.theta_prime_hat.data))) < 1e-10


def test_gradient_through_the_closure():
    model, s = _setup(1000.0, wet=True, n_acoustic_substeps=2)
    weight = np.random.default_rng(3).standard_normal(s.theta_prime_hat.data.shape)

    def loss(x):
        out = model.step(s._replace(theta_prime_hat=s.theta_prime_hat.replace(
            data=s.theta_prime_hat.data * x)), 10.0)
        return jnp.sum(weight * jnp.real(out.theta_prime_hat.data))

    assert abs(float(jax.grad(loss)(1.0))) > 0.0
    check_grads(loss, (1.0,), order=1, modes=("rev",), eps=1e-5)
