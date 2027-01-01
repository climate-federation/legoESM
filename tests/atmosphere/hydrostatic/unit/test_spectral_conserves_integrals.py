"""The spectral hydrostatic cores keep mass, energy and axial angular momentum
to rounding over a mountain, whatever the time stepping and the damping; and
the training rollouts step and damp as the model class does (fp64)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import speedy_pe as speedy  # noqa: E402
from legoesm.atmosphere.idealized.baroclinic_wave import (  # noqa: E402
    baroclinic_wave_init_spectral,
)
from legoesm.grids.gaussian import (  # noqa: E402
    create_gaussian_grid,
    sh_analysis,
    sh_synthesis,
    sh_synthesis_3d,
    uv_from_vordiv_3d,
)
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402


def mountain_wave(grid, sigma, height=2500.0):
    """Baroclinic wave with a mountain put under it, p_s adjusted
    hydrostatically: unbalanced, so the first days are active."""
    s = baroclinic_wave_init_spectral(grid, sigma)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    r = np.arccos(np.clip(np.sin(lat) * np.sin(0.6) + np.cos(lat) * np.cos(0.6)
                          * np.cos(lon - 1.7), -1, 1))
    phis = sh_analysis(grid, jnp.asarray(constants.g * height * np.exp(-(r / 0.25) ** 2)))
    T = sh_synthesis_3d(grid, s.T_hat.data)[..., -1]
    lnps = s.lnps_hat.data - sh_analysis(
        grid, sh_synthesis(grid, phis) / (constants.R_d * T))
    return s._replace(phis_hat=s.phis_hat.replace(data=phis.astype(s.phis_hat.data.dtype)),
                      lnps_hat=s.lnps_hat.replace(data=lnps))


@pytest.fixture(scope="module")
def deck():
    grid, sigma = create_gaussian_grid(n_max=21), create_sigma_coordinate(8)
    return grid, sigma, mountain_wave(grid, sigma)


def _drift(state, new, grid, sigma, c_p=constants.c_pd):
    (m0, e0, s0), (m1, e1, s1) = (
        [float(x) for x in pe.integrals(s, grid, sigma, c_p)] for s in (state, new))
    p_s = jnp.exp(sh_synthesis(grid, state.lnps_hat.data))
    arm = float(jnp.sum(grid.grid_area * grid.radius * grid.cos_lat[:, None] * p_s))
    return abs(m1 / m0 - 1), abs(e1 / e0 - 1), abs(s1 - s0) / arm     # last: m/s


CONFIGS = {
    "explicit": dict(),
    "semi_implicit": dict(semi_implicit=True),
    "leapfrog_si": dict(semi_implicit=True, time_integrator="leapfrog_si",
                        implicit_hyperdiff=True),
    "filter_sponge": dict(spectral_filter_strength=0.01, sponge_tau=3600.0),
    "implicit_diffusion": dict(implicit_hyperdiff=True),
    "two_thirds": dict(dealiasing_fraction=2.0 / 3.0),
}


@pytest.mark.parametrize("name", CONFIGS)
def test_model_keeps_mass_and_energy_over_a_mountain(deck, name):
    grid, sigma, start = deck
    model = pe.SpectralPrimitiveEquationModel(
        grid, sigma, pe.SpectralPEConfig(hyperdiff_coeff=2e17, **CONFIGS[name]))
    s = start
    for _ in range(12):
        s = model.step(s, 1200.0)
    mass, energy, _ = _drift(start, s, grid, sigma)
    assert mass < 1e-13 and energy < 1e-13, (mass, energy)
    # the state did move: heat went into wind
    assert float(jnp.abs(s.div_hat.data - start.div_hat.data).max()) > 1e-6


@pytest.mark.parametrize("name", CONFIGS)
def test_model_keeps_angular_momentum_without_mountain(deck, name):
    grid, sigma, _ = deck
    start = baroclinic_wave_init_spectral(grid, sigma)
    model = pe.SpectralPrimitiveEquationModel(
        grid, sigma, pe.SpectralPEConfig(hyperdiff_coeff=2e17, **CONFIGS[name]))
    s = start
    for _ in range(12):
        s = model.step(s, 1200.0)
    mass, energy, wind = _drift(start, s, grid, sigma)
    assert mass < 1e-13 and energy < 1e-13 and wind < 1e-10, (mass, energy, wind)


@pytest.mark.parametrize("extra", [dict(), dict(dealiasing_fraction=2.0 / 3.0)])
def test_dynamics_tendency_makes_nothing_but_the_mountain_torque(deck, extra):
    grid, sigma, start = deck
    cfg = pe.SpectralPEConfig(hyperdiff_coeff=2e17, **extra)
    model = pe.SpectralPrimitiveEquationModel(grid, sigma, cfg)
    s = start
    for _ in range(6):
        s = model.step(s, 1200.0)
    mass, energy, spin = pe.integral_rates(
        s, pe.spectral_pe_tendencies(s, grid, sigma, cfg), grid, sigma)
    m0, e0, _ = pe.integrals(s, grid, sigma)
    p_s = jnp.exp(sh_synthesis(grid, s.lnps_hat.data))
    torque = pe.mountain_torque(s.phis_hat.data, p_s, grid)
    arm = jnp.sum(grid.grid_area * grid.radius * grid.cos_lat[:, None] * p_s)
    assert abs(float(mass / m0)) < 1e-18 and abs(float(energy / e0)) < 1e-18   # 1/s
    assert abs(float(torque / arm)) > 1e-8                                     # m/s2
    assert abs(float((spin - torque) / arm)) < 1e-16


def test_damping_loss_returns_to_its_own_layer(deck):
    """Each layer keeps ``c_p T + K`` and its angular momentum: nothing is
    carried from one level to another, and the wind stays damped."""
    grid, sigma, start = deck
    keep = jnp.exp(-(grid.ls / 10.0) ** 4)
    pre = pe.SpectralPrimitiveEquationModel(
        grid, sigma, pe.SpectralPEConfig(hyperdiff_coeff=2e17)).step(start, 1200.0)
    raw = pe.apply_spectral_filter_to_state(pre, keep)
    post = pe.return_damping_loss(pre, raw, grid, sigma)
    area, cos = grid.grid_area[..., None], grid.cos_lat[:, None, None]

    def layers(s):
        u, v = (x / cos for x in uv_from_vordiv_3d(grid, s.vor_hat.data, s.div_hat.data))
        w = area * sigma.layer_thickness_dp(jnp.exp(sh_synthesis(grid, s.lnps_hat.data)))
        k = 0.5 * (u ** 2 + v ** 2)
        cpT = constants.c_pd * sh_synthesis_3d(grid, s.T_hat.data)
        return (np.asarray(jnp.sum(w * (cpT + k), (0, 1))),
                np.asarray(jnp.sum(w * u * cos, (0, 1)) / jnp.sum(w * cos, (0, 1))),
                np.asarray(jnp.sum(w * k, (0, 1))))
    (h0, m0, k0), (h1, m1, k1), (h2, m2, _) = map(layers, (pre, post, raw))
    np.testing.assert_allclose(h1, h0, rtol=1e-14)
    np.testing.assert_allclose(m1, m0, atol=1e-11)
    assert np.abs(h2 / h0 - 1).max() > 1e-9 and np.abs(m2 - m0).max() > 1e-6  # not without it
    assert (k1 < k0).all()


@pytest.mark.parametrize("substeps", [1, 2])
def test_semi_implicit_step_keeps_an_fp32_state_fp32(deck, substeps):
    """The matrices are fp64 and must not promote the state.  Its mean ln p_s
    coefficient, 41, rounds at 2e-6 in fp32: 5e-7 of the mass per step."""
    grid, sigma, start = deck
    model = pe.SpectralPrimitiveEquationModel(grid, sigma, pe.SpectralPEConfig(
        hyperdiff_coeff=2e17, semi_implicit=True, si_substeps=substeps))
    start = jax.tree.map(lambda x: x.astype(
        jnp.complex64 if jnp.iscomplexobj(x) else jnp.float32), start)
    s = start
    for _ in range(3):
        s = model.step(s, 1800.0)
    assert [x.dtype for x in jax.tree.leaves(s)] == [x.dtype for x in jax.tree.leaves(start)]
    mass, energy, _ = _drift(start, s, grid, sigma)
    assert mass < 3 * 5.5e-7 and energy < 1e-7, (mass, energy)


def test_an_fp32_state_stores_the_energy_and_momentum_it_is_given(deck):
    """Each level rounds its mean temperature and its rotation on its own; what one
    drops, the next takes.  Left is what the top one drops, an eighth of the air."""
    grid, sigma, start = deck
    fp32 = jax.tree.map(lambda x: x.astype(
        jnp.complex64 if jnp.iscomplexobj(x) else jnp.float32), start)
    base = pe.integrals(fp32, grid, sigma)
    air = float(jnp.sum(grid.grid_area * grid.radius * grid.cos_lat[:, None])) * 1e5
    top = [0.5 * np.spacing(np.abs(np.float32(x[mode, 0].real))) for x, mode in (
        (fp32.T_hat.data, 0),
        (fp32.vor_hat.data, int(np.argmax((np.asarray(grid.ls) == 1) & (np.asarray(grid.ms) == 0)))))]
    inertia, mass = (float(x[0]) for x in pe._sums(fp32, grid, sigma, constants.c_pd)[-2:])
    bound = (top[0] / np.sqrt(4 * np.pi) * constants.c_pd * mass / float(base[1]),
             top[1] / pe._VOR_HAT_OF_TURN * inertia / air)
    miss = []
    for k in range(12):         # warmer by k/7 of 1e-6, faster by k/7 of 1e-3 m/s
        want = (base[0], base[1] * (1 + 1e-6 * k / 7), base[2] + 1e-3 * k / 7 * air)
        got = pe.integrals(pe.with_integrals(fp32, want, grid, sigma), grid, sigma)
        miss.append((abs(float(got[1] / want[1]) - 1), abs(float(got[2] - want[2])) / air))
    energy, wind = np.max(miss, axis=0)
    print(energy, wind, bound)
    assert energy < 1.01 * bound[0] and wind < 1.01 * bound[1], (energy, wind, bound)


def test_the_energy_of_a_stored_reversal_is_counted(deck):
    """-(2^-12 + 2^-35) is an fp32 number, its distance to 2^-12 is not: rounded, the
    faster wind looked like a reversal at equal speed, 4e-8 of the energy."""
    grid, sigma, start = deck
    axis = int(np.argmax((np.asarray(grid.ls) == 1) & (np.asarray(grid.ms) == 0)))
    zero = jnp.zeros_like(start.T_hat.data)

    def spun(x):
        return start._replace(
            **{f: getattr(start, f).replace(data=y.astype(jnp.complex64)) for f, y in (
                ("vor_hat", zero.at[axis].set(x)), ("div_hat", zero),
                ("T_hat", zero.at[0].set(250.0 * np.sqrt(4 * np.pi))),
                ("lnps_hat", start.lnps_hat.data * (np.arange(grid.n_sh) == 0)),
                ("phis_hat", 0.0 * start.phis_hat.data))})
    a = spun(2.0 ** -12)
    mass, energy, _ = pe.integrals(a, grid, sigma)
    want = (mass, energy, pe.integrals(spun(-(2.0 ** -12 + 2.0 ** -35)), grid, sigma)[2])
    b = pe.with_integrals(a, want, grid, sigma)
    assert float(jnp.max(b.vor_hat.data[axis].real)) < -(2.0 ** -12)
    miss = abs(float(pe.integrals(b, grid, sigma)[1] / energy) - 1)
    print(miss)
    assert miss < 5e-9          # the top level's last digit of T


def test_the_stored_change_is_differentiable():
    x = jnp.asarray(np.linspace(700.0, 900.0, 6)[None] + 0j, jnp.complex64)
    w = jnp.asarray([0.02, 0.1, 0.2, 0.3, 0.2, 0.18])
    grad = jax.grad(lambda c: jnp.sum(w * pe._add_to_levels(x, 0, c, w)[0].real))(0.3)
    np.testing.assert_allclose(grad, jnp.sum(w), rtol=1e-6)


@pytest.mark.parametrize("implicit", [False, True])
def test_without_frictional_heating_the_energy_is_lost(deck, implicit):
    """The flag means the same for the explicit and the implicit diffusion."""
    grid, sigma, _ = deck
    start = baroclinic_wave_init_spectral(grid, sigma)
    lost = []
    for heating in (True, False):
        model = pe.SpectralPrimitiveEquationModel(grid, sigma, pe.SpectralPEConfig(
            hyperdiff_coeff=2e17, implicit_hyperdiff=implicit,
            frictional_heating=heating))
        s = start
        for _ in range(3):
            s = model.step(s, 1200.0)
        e0, e1 = (float(pe.integrals(x, grid, sigma)[1]) for x in (start, s))
        lost.append(1.0 - e1 / e0)
    assert abs(lost[0]) < 1e-14 and lost[1] > 1e-9, lost


@pytest.mark.parametrize("name", ["explicit", "semi_implicit", "filter_sponge",
                                  "implicit_diffusion", "two_thirds"])
def test_training_step_is_the_model_step(deck, name):
    """The functional rollout steps and damps as the class: same state, and
    the sponge works (it once got the wavenumbers for its T factor)."""
    from legoesm.training import neural_gcm_spectral as ng
    grid, sigma, start = deck
    cfg = pe.SpectralPEConfig(hyperdiff_coeff=2e17, **CONFIGS[name])
    dt = 1200.0
    model = pe.SpectralPrimitiveEquationModel(grid, sigma, cfg)
    want = model.step(start, dt)
    sponge = (pe.compute_sponge_factor(sigma.sigma_full, cfg.sponge_sigma, cfg.sponge_tau, dt)
              if cfg.sponge_tau > 0 else None)
    filt = (pe.compute_spectral_filter(
        grid.ls, grid.n_max, order=cfg.spectral_filter_order,
        cutoff_fraction=cfg.spectral_filter_strength)
        if cfg.spectral_filter_strength > 0 else None)
    step = ng._make_spectral_integrator(cfg, grid, sigma, dt, cfg.time_integrator)
    damp = ng._make_damping(cfg, grid, sigma, dt, sponge, filt)
    got = damp(step(start, lambda s: pe.spectral_pe_tendencies(s, grid, sigma, cfg)))
    for f in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
        a, b = np.asarray(getattr(got, f).data), np.asarray(getattr(want, f).data)
        np.testing.assert_allclose(a, b, atol=1e-11 * np.abs(b).max())
    mass, energy, _ = _drift(start, got, grid, sigma)
    assert mass < 1e-14 and energy < 1e-14, (mass, energy)


def _speedy(**kw):
    grid = speedy.create_speedy_grid(30, radius=constants.R_earth, omega=constants.Omega)
    cfg = speedy.SpeedyDycoreConfig(
        rgas=constants.R_d, akap=constants.kappa, grav=constants.g, **kw)
    return speedy.SpeedyPrimitiveEquationModel(
        grid, speedy.speedy_sigma_coordinate(8), cfg)


def test_speedy_keeps_energy_and_momentum_and_plain_speedy_does_not():
    def run(model):
        grid, sigma = model.grid, model.sigma_coord
        start = s = baroclinic_wave_init_spectral(grid, sigma)
        for _ in range(20):
            s = model.step(s, 2400.0)
        return _drift(start, s, grid, sigma, constants.R_d / constants.kappa)
    mass, energy, wind = run(_speedy())
    assert mass < 1e-13 and energy < 1e-13 and wind < 1e-10, (mass, energy, wind)
    _, energy, wind = run(_speedy(conserve_energy_and_momentum=False))
    assert energy > 1e-7 and wind > 1e-4, (energy, wind)


def test_speedy_conserves_with_a_mountain():
    model = _speedy()
    start = s = mountain_wave(model.grid, model.sigma_coord, 1000.0)
    for _ in range(12):
        s = model.step(s, 2400.0)
    mass, energy, _ = _drift(start, s, model.grid, model.sigma_coord,
                             constants.R_d / constants.kappa)
    assert mass < 1e-13 and energy < 1e-13, (mass, energy)


def test_speedy_friction_free_push_makes_wind_not_cold():
    """A constant solid-body acceleration of a resting isothermal atmosphere
    on a planet that does not turn: the energy gain is the kinetic energy of
    the wind it makes, not a first-order quadrature of it."""
    base = _speedy()
    grid = speedy.create_speedy_grid(30, radius=constants.R_earth, omega=0.0)
    model = speedy.SpeedyPrimitiveEquationModel(grid, base.sigma_coord, base.config)
    rest = baroclinic_wave_init_spectral(grid, base.sigma_coord)
    zero = jax.tree.map(jnp.zeros_like, rest)
    start = zero._replace(
        T_hat=zero.T_hat.replace(data=zero.T_hat.data.at[0].set(
            280.0 * np.sqrt(4 * np.pi))),
        lnps_hat=zero.lnps_hat.replace(data=zero.lnps_hat.data.at[0].set(
            np.log(1e5) * np.sqrt(4 * np.pi))))
    rate = 1e-5 / constants.R_earth                       # rad/s2, 1e-5 m/s2
    push = zero._replace(vor_hat=zero.vor_hat.replace(data=pe._with_rotation(
        zero.vor_hat.data, jnp.full(8, rate), grid)))
    s, n, dt = start, 12, 2400.0
    for _ in range(n):
        s = model.step(s, dt, lambda *_: push)
    c_p = constants.R_d / constants.kappa
    e0, e1 = (float(pe.integrals(x, grid, model.sigma_coord, c_p)[1]) for x in (start, s))
    arm2 = float(jnp.sum(grid.grid_area * grid.cos_lat[:, None] ** 2)) * 1e5
    want = 0.5 * (1e-5 * n * dt) ** 2 * arm2
    assert abs((e1 - e0) / want - 1.0) < 1e-3, (e1 - e0, want)
    u = uv_from_vordiv_3d(grid, s.vor_hat.data, s.div_hat.data)[0] / grid.cos_lat[:, None, None]
    air = pe.layer_mass(s, grid, model.sigma_coord) * grid.grid_area[..., None]
    assert abs(0.5 * float(jnp.sum(air * u ** 2)) / want - 1.0) < 1e-3    # wind, not heat


def test_faithful_speedy_ignores_the_closure():
    out = []
    for on in (True, False):
        model = _speedy(speedy_mean_lnps_invariant=True, conserve_energy_and_momentum=on)
        assert not model.config.closes_budgets
        s = baroclinic_wave_init_spectral(model.grid, model.sigma_coord)
        for _ in range(3):
            s = model.step(s, 2400.0)
        out.append(s)
    for f in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
        np.testing.assert_array_equal(*(np.asarray(getattr(s, f).data) for s in out))
