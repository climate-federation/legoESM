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
    "explicit_no_heat_mask": dict(dealiasing_fraction=2.0 / 3.0),
    "semi_implicit": dict(semi_implicit=True),
    "leapfrog_si": dict(semi_implicit=True, time_integrator="leapfrog_si",
                        implicit_hyperdiff=True),
    "filter_sponge": dict(spectral_filter_strength=0.01, sponge_tau=3600.0),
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
    assert max(mass, energy) < 1e-13 and wind < 1e-10, (mass, energy, wind)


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


@pytest.mark.parametrize("name", ["explicit", "semi_implicit", "filter_sponge"])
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
    damp = ng._make_damping(cfg, grid, sigma, sponge, filt)
    got = damp(step(start, lambda s: pe.spectral_pe_tendencies(s, grid, sigma, cfg)))
    for f in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
        a, b = np.asarray(getattr(got, f).data), np.asarray(getattr(want, f).data)
        np.testing.assert_allclose(a, b, atol=1e-11 * np.abs(b).max())
    mass, energy, _ = _drift(start, got, grid, sigma)
    assert max(mass, energy) < 1e-14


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
