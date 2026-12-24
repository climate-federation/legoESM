"""Physical-height terrain balance and unfixed budgets, issue #2821.

Protocol: docs/atmosphere/spectral_nh_terrain_2821_preregister.md.
The case/measurement helpers are also used by the SLURM before/after probe.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import spectral_nh as sn
from legoesm.atmosphere.dynamics.gcm.compressible_euler import compute_exner_perturbation
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import isothermal_theta_ref
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import (
    create_gaussian_grid, sh_analysis, sh_analysis_3d, sh_synthesis_3d,
    uv_from_vordiv_3d,
)
from legoesm.grids.vertical import (
    compute_base_state_3d, compute_terrain_metric, create_height_coordinate,
)


@pytest.fixture(autouse=True)
def fp64_policy():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(previous)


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
    cfg = module.SpectralNHConfig(
        g=constants.g, hyperdiff_coeff=0.0, hyperdiff_order=2,
        sponge_width=10000.0, sponge_coeff=0.0, n_acoustic_substeps=20,
        small_earth_factor=1.0, semi_implicit_acoustic=semi_implicit,
        dealiasing_fraction=0.667, fix_mass=False, anchor_mass_to_initial=False,
        rotating=True, water_vapour_slot=None, condensate_slots=(),
    )
    return module.SpectralCompressibleEulerModel(grid, hc, tm, cfg), state


def physical_fields(model, state):
    grid, hc, tm = model.grid, model.height_coord, model.terrain_metric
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


def measure(model, state, *, n_steps=150):
    initial_mass = float(model.compute_dry_mass(state))
    initial_energy = float(total_energy(model, state))
    for _ in range(n_steps):
        state = model.step(state, 6.0)
    u, v, w, _, _ = physical_fields(model, state)
    assert all(np.isfinite(np.asarray(f.data)).all() for f in state)
    return {
        "max_abs_u": float(jnp.max(jnp.abs(u))),
        "max_abs_v": float(jnp.max(jnp.abs(v))),
        "max_abs_w": float(jnp.max(jnp.abs(w))),
        "relative_mass_change": float(model.compute_dry_mass(state)) / initial_mass - 1.0,
        "relative_energy_change": float(total_energy(model, state)) / initial_energy - 1.0,
        "initial_mass": initial_mass, "initial_energy": initial_energy,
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
