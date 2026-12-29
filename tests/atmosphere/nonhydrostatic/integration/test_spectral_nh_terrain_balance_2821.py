"""Physical-height terrain balance and unfixed budgets, issue #2821.

Protocol: docs/atmosphere/spectral_nh_terrain_2821_preregister.md.
The case/measurement helpers are also used by the SLURM before/after probe.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import spectral_nh as sn
from legoesm.atmosphere.dynamics.gcm.compressible_euler import compute_exner_perturbation
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import isothermal_theta_ref
from legoesm.atmosphere.physics._shared import exner_function, exner_to_pressure
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.diagnostics.angular_momentum import compute_atmospheric_angular_momentum
from legoesm.grids.gaussian import (
    create_gaussian_grid, dealiasing_mask, sh_analysis, sh_analysis_3d, sh_synthesis_3d,
    spectral_gradient_3d, uv_from_vordiv_3d,
)
from legoesm.grids.vertical import (
    compute_base_state_3d, compute_terrain_metric, create_height_coordinate,
    height_surface_extrapolation,
)


@pytest.fixture(autouse=True)
def fp64_policy():
    previous = get_policy()
    previous_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(previous)
        jax.config.update("jax_enable_x64", previous_x64)


def terrain_case(n_max=21, height=2000.0, *, semi_implicit=False,
                 isothermal=False, moving=False, module=sn):
    """One physical IC, independent of the model arm being measured."""
    grid = create_gaussian_grid(n_max, radius=constants.R_earth,
                                omega=constants.Omega)
    theta_fn = isothermal_theta_ref(T0=250.0) if isothermal else None
    hc = create_height_coordinate(30, 30000.0, theta_fn)
    # Great-circle Gaussian centred at the equator and longitude pi.
    cosine = jnp.cos(grid.lat[:, None]) * jnp.cos(grid.lon2d - jnp.pi)
    distance = grid.radius * jnp.arccos(jnp.clip(cosine, -1.0, 1.0))
    h = sn.band_limited_orography(
        grid, height * jnp.exp(-(distance / 2000000.0) ** 2), 0.667)
    tm = compute_terrain_metric(h, hc)
    physical = compute_base_state_3d(hc, tm, theta_fn)
    state = module.nh_rest_state_spectral(grid, hc)
    theta_p = physical.theta - hc.theta_ref
    if moving:
        theta_p = theta_p + 0.2 * jnp.cos(grid.lat[:, None, None]) * jnp.cos(
            grid.lon2d[..., None]) * jnp.sin(jnp.pi * hc.z_full / hc.H)
        # A nonzero, resolved solid rotation; physical w is independently
        # nonhydrostatic. No tracer/moisture and no state-dependent switches.
        vort = 2.0 * 5.0 / grid.radius * jnp.sin(grid.lat[:, None, None])
        state = state._replace(
            vor_hat=state.vor_hat.replace(data=sh_analysis_3d(
                grid, jnp.broadcast_to(vort, theta_p.shape))),
            w_hat=state.w_hat.replace(data=sh_analysis_3d(
                grid, 0.1 * jnp.cos(grid.lat[:, None, None])
                * jnp.cos(grid.lon2d[..., None])
                * jnp.sin(jnp.pi * hc.z_half / hc.H))),
        )
    state = state._replace(
        theta_prime_hat=state.theta_prime_hat.replace(
            data=sh_analysis_3d(grid, theta_p)),
        jrho_prime_hat=state.jrho_prime_hat.replace(
            data=sh_analysis_3d(grid, tm.jacobian[..., None]
                                * (physical.rho - hc.rho_ref))),
        phis_hat=state.phis_hat.replace(data=sh_analysis(grid, constants.g * h)),
    )
    if moving:
        # Identical kinematic boundary in BOTH arms before budgeting energy.
        uc, vc = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
        dhdx, dhdy = spectral_gradient_3d(grid, sh_analysis_3d(grid, h[..., None]))
        ground = (height_surface_extrapolation(uc, hc.dz) * dhdx[..., 0]
                  + height_surface_extrapolation(vc, hc.dz) * dhdy[..., 0]) / grid.cos_lat[:, None]
        ground_hat = sh_analysis(grid, ground) * dealiasing_mask(grid, 0.667)
        state = state._replace(w_hat=state.w_hat.replace(
            data=state.w_hat.data.at[:, 0].set(0.0).at[:, -1].set(ground_hat)))
    cfg = module.SpectralNHConfig(
        g=constants.g, hyperdiff_coeff=0.0, hyperdiff_order=2,
        sponge_width=10000.0, sponge_coeff=0.0, n_acoustic_substeps=20,
        small_earth_factor=1.0, semi_implicit_acoustic=semi_implicit,
        dealiasing_fraction=0.667, fix_mass=False, anchor_mass_to_initial=False,
        rotating=True, water_vapour_slot=None, condensate_slots=(),
    )
    return module.SpectralCompressibleEulerModel(grid, hc, tm, cfg), state


def physical_fields(model, state):
    grid, tm = model.grid, model.terrain_metric
    uc, vc = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
    u, v = uc / grid.cos_lat[:, None, None], vc / grid.cos_lat[:, None, None]
    w = sh_synthesis_3d(grid, state.w_hat.data)
    theta_p = sh_synthesis_3d(grid, state.theta_prime_hat.data)
    rho_p = sh_synthesis_3d(grid, state.jrho_prime_hat.data) / tm.jacobian[..., None]
    return u, v, w, theta_p, rho_p


def total_energy(model, state):
    """Full dry energy, not KE alone or theta times reference Exner.

    Existing compute_nh_energy is cube-specific and uses approximate
    temperature and reference height; it cannot measure this terrain budget.
    EOS is shared with the core; use physical height and physical velocity.
    """
    u, v, w, theta_p, rho_p = physical_fields(model, state)
    hc, tm = model.height_coord, model.terrain_metric
    rho = hc.rho_ref + rho_p
    theta = hc.theta_ref + theta_p
    pi = hc.exner_ref + compute_exner_perturbation(rho_p, theta_p, hc)
    wf = 0.5 * (w[..., :-1] + w[..., 1:])
    specific = (constants.c_vd * theta * pi
                + constants.g * tm.z_full_3d
                + 0.5 * (u * u + v * v + wf * wf))
    mass = (rho * tm.jacobian[..., None] * hc.dz
            * model.grid.grid_area[..., None])
    return jnp.sum(mass * specific)


def momentum_budget(model, state):
    """Absolute axial AAM and mountain torque, shallow-sphere convention.

    Reuse the shared NH AAM diagnostic with J*rho as coordinate density.
    Positive torque increases eastward angular momentum. At the bottom the
    outward atmospheric normal has +grad(h), so pressure force is -p grad(h)
    and axial torque is -integral(p_surface * d_lambda(h) dA).
    Ground pressure is extrapolated with the shared MPAS-A weights; this is
    a diagnostic quadrature, not a proof of discrete momentum closure.
    """
    grid, hc, tm = model.grid, model.height_coord, model.terrain_metric
    u, _, _, theta_p, rho_p = physical_fields(model, state)
    lat = jnp.broadcast_to(grid.lat[:, None], grid.grid_area.shape)
    adapter = SimpleNamespace(radius=grid.radius, lat=lat[None],
                              area=grid.grid_area[None])
    _, aam = compute_atmospheric_angular_momentum(
        u[None], ((hc.rho_ref + rho_p) * tm.jacobian[..., None])[None], adapter, hc)
    pi = hc.exner_ref + compute_exner_perturbation(rho_p, theta_p, hc)
    pressure = exner_to_pressure(pi)
    pressure_sfc = height_surface_extrapolation(pressure, hc.dz)
    dhdx, _ = spectral_gradient_3d(grid, sh_analysis_3d(grid, tm.z_s[..., None]))
    d_lambda_h = dhdx[..., 0] * grid.radius * grid.cos_lat[:, None]
    torque = -jnp.sum(pressure_sfc * d_lambda_h * grid.grid_area)
    return aam, float(torque)


def measure(model, state, *, n_steps=150):
    initial_mass = float(model.compute_dry_mass(state))
    initial_energy = float(total_energy(model, state))
    initial_aam, torque_old = momentum_budget(model, state)
    integrated_torque = 0.0
    for _ in range(n_steps):
        state = model.step(state, 6.0)
        final_aam, torque = momentum_budget(model, state)
        integrated_torque += 3.0 * (torque_old + torque)
        torque_old = torque
    u, v, w, _, _ = physical_fields(model, state)
    assert all(np.isfinite(np.asarray(f.data)).all() for f in state)
    return {
        "max_abs_u": float(jnp.max(jnp.abs(u))),
        "max_abs_v": float(jnp.max(jnp.abs(v))),
        "max_abs_w": float(jnp.max(jnp.abs(w))),
        "relative_mass_change": float(model.compute_dry_mass(state)) / initial_mass - 1.0,
        "relative_energy_change": float(total_energy(model, state)) / initial_energy - 1.0,
        "initial_mass": initial_mass, "initial_energy": initial_energy,
        "final_mass": float(model.compute_dry_mass(state)),
        "final_energy": float(total_energy(model, state)),
        "initial_aam": initial_aam, "final_aam": final_aam,
        "aam_change": final_aam - initial_aam,
        "integrated_mountain_torque": integrated_torque,
        "aam_budget_residual": final_aam - initial_aam - integrated_torque,
        "n_steps": n_steps, "dt": 6.0,
    }


@pytest.mark.parametrize("n_max", [21, 42])
@pytest.mark.parametrize("height", [1000.0, 2000.0])
def test_resting_over_band_limited_hill(n_max, height):
    model, state = terrain_case(n_max, height)
    result = measure(model, state)
    assert max(result["max_abs_u"], result["max_abs_v"]) < 0.1, result
    assert abs(result["relative_mass_change"]) < 1e-13, result


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_gradient_through_one_terrain_step(semi_implicit):
    model, state = terrain_case(semi_implicit=semi_implicit, moving=True)
    direction = sh_analysis_3d(model.grid, jnp.broadcast_to(
        jnp.cos(model.grid.lat[:, None, None]) * jnp.cos(model.grid.lon2d[..., None]),
        (model.grid.n_lat, model.grid.n_lon, model.height_coord.n_levels)))

    def loss(amplitude):
        s = state._replace(theta_prime_hat=state.theta_prime_hat.replace(
            data=state.theta_prime_hat.data + amplitude * direction))
        out = model.step(s, 6.0)
        u, v, w, _, _ = physical_fields(model, out)
        return jnp.mean(u * u + v * v) + jnp.mean(w * w)

    derivative = jax.grad(loss)(0.1)
    eps = 1e-4
    finite_difference = (loss(0.1 + eps) - loss(0.1 - eps)) / (2 * eps)
    assert jnp.isfinite(derivative) and jnp.abs(derivative) > 0
    np.testing.assert_allclose(derivative, finite_difference, rtol=1e-5, atol=1e-8)
    print(f"gradient semi_implicit={semi_implicit}: AD={float(derivative):.17g}, "
          f"FD={float(finite_difference):.17g}")


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_cross_surface_acoustic_transport(semi_implicit):
    """A nonzero physical w tangent to the levels carries NO vertical flux."""
    model, state = terrain_case(semi_implicit=semi_implicit, moving=True)
    u, v, _, _, _ = physical_fields(model, state)
    _, _, projection = sn._terrain_terms(
        u, v, model.grid, model.height_coord, model.terrain_metric)
    zeros = jnp.zeros_like(u)
    kernel = (sn._acoustic_substeps_grid_semi_implicit if semi_implicit
              else sn._acoustic_substeps_grid)
    # Isolate transport: no pressure perturbation and g=0 in this synthetic
    # kernel call. Nonzero projection is the planted violation's carrier.
    cfg = model.config._replace(g=0.0)
    args = (projection, zeros, zeros, 0.1, 3,
            model.height_coord, model.terrain_metric, cfg)
    (_, theta, rho), flux = kernel(*args, return_mass_flux=True,
                                   terrain_projection=projection)
    (_, _, _), wrong_flux = kernel(*args, return_mass_flux=True)
    assert jnp.max(jnp.abs(projection)) > 1e-6
    assert jnp.max(jnp.abs(wrong_flux)) > 1e-8
    np.testing.assert_array_equal(theta, zeros)
    np.testing.assert_array_equal(rho, zeros)
    np.testing.assert_array_equal(flux, jnp.zeros_like(flux))
    out = model.step(state, 6.0)
    u, v, _, _, _ = physical_fields(model, out)
    _, _, end_projection = sn._terrain_terms(
        u, v, model.grid, model.height_coord, model.terrain_metric)
    expected_ground = sh_analysis(model.grid, end_projection[..., -1]) * dealiasing_mask(
        model.grid, model.config.dealiasing_fraction)
    np.testing.assert_allclose(out.w_hat.data[:, -1], expected_ground, rtol=0.0, atol=1e-13)


def test_terrain_rest_initializer_uses_shared_physical_base():
    model, expected = terrain_case()
    state = sn.nh_rest_state_spectral(
        model.grid, model.height_coord, terrain_metric=model.terrain_metric)
    assert jnp.max(jnp.abs(expected.jrho_prime_hat.data)) > 1e-3
    np.testing.assert_array_equal(state.theta_prime_hat.data, expected.theta_prime_hat.data)
    np.testing.assert_array_equal(state.jrho_prime_hat.data, expected.jrho_prime_hat.data)


def test_full_energy_uses_physical_height_and_eos():
    """Known changes reject reference-height and reference-Exner proxies."""
    model, state = terrain_case()
    energy = float(total_energy(model, state))
    mass = float(model.compute_dry_mass(state))
    original_metric = model.terrain_metric
    model.terrain_metric = original_metric._replace(
        z_full_3d=original_metric.z_full_3d + 100.0)
    raised = float(total_energy(model, state))
    model.terrain_metric = original_metric
    expected_change = constants.g * 100.0 * mass
    assert expected_change > 1e-4 * energy
    assert abs((raised - energy) - expected_change) < 1e-13 * energy

    # At fixed theta: internal energy scales as rho**gamma, potential
    # energy as rho. A reference-Exner temperature would scale BOTH linearly.
    _, _, _, _, rho_p = physical_fields(model, state)
    weight = (model.grid.grid_area[..., None] * original_metric.jacobian[..., None]
              * model.height_coord.dz * (model.height_coord.rho_ref + rho_p))
    potential = float(jnp.sum(weight * constants.g * original_metric.z_full_3d))
    factor = 1.1
    jrho0_hat = sh_analysis_3d(model.grid,
        original_metric.jacobian[..., None] * model.height_coord.rho_ref)
    denser = state._replace(jrho_prime_hat=state.jrho_prime_hat.replace(
        data=factor * state.jrho_prime_hat.data + (factor - 1.0) * jrho0_hat))
    expected = ((energy - potential) * factor ** (constants.c_pd / constants.c_vd)
                + factor * potential)
    assert abs(expected - factor * energy) > 1e-3 * energy
    assert abs(float(total_energy(model, denser)) - expected) < 1e-13 * energy


def test_terrain_requires_three_levels_but_flat_does_not():
    """The shared ground extrapolation needs the lowest three full levels."""
    grid = create_gaussian_grid(3)
    hc = create_height_coordinate(2, 30000.0)
    shape = (grid.n_lat, grid.n_lon)
    flat = compute_terrain_metric(jnp.zeros(shape), hc)
    sn.SpectralCompressibleEulerModel(grid, hc, flat)
    terrain = compute_terrain_metric(jnp.full(shape, 1000.0), hc)
    with pytest.raises(ValueError, match=">= 3 levels"):
        sn.SpectralCompressibleEulerModel(grid, hc, terrain)


def test_mountain_torque_sign_and_density_scaling():
    """Analytic resolved pressure/terrain pair gives positive axial torque."""
    model, state = terrain_case(height=0.0)
    grid, hc = model.grid, model.height_coord
    x = jnp.cos(grid.lat[:, None]) * jnp.cos(grid.lon2d)
    y = jnp.cos(grid.lat[:, None]) * jnp.sin(grid.lon2d)
    model.terrain_metric = compute_terrain_metric(1000.0 + 100.0 * x, hc)
    pressure = constants.p_ref * (1.0 + 0.01 * y[..., None])
    theta = hc.theta_ref
    pi = exner_function(pressure)
    rho = pressure / (constants.R_d * theta * pi)
    J = model.terrain_metric.jacobian[..., None]
    state = state._replace(jrho_prime_hat=state.jrho_prime_hat.replace(
        data=sh_analysis_3d(grid, J * (rho - hc.rho_ref))))
    aam, torque = momentum_budget(model, state)
    expected = 0.01 * constants.p_ref * 100.0 * 4.0 * jnp.pi * grid.radius**2 / 3.0
    assert torque > 0.0
    assert abs(torque / expected - 1.0) < 1e-13
    factor = 1.1
    density0 = sh_analysis_3d(grid, J * hc.rho_ref)
    denser = state._replace(jrho_prime_hat=state.jrho_prime_hat.replace(
        data=factor * state.jrho_prime_hat.data + (factor - 1.0) * density0))
    aam2, torque2 = momentum_budget(model, denser)
    assert abs(aam2 / aam - factor) < 1e-13
    assert abs(torque2 / torque - factor ** (constants.c_pd / constants.c_vd)) < 1e-13
