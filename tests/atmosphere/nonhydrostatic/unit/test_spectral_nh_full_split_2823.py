"""Spectral NH core: the two defects behind the undamped blow-up of #2823.

``substep_horizontal_acoustic=False`` holds the horizontal pressure force and
mass divergence over each RK stage while the vertical terms are substepped;
one linearised step then amplifies a resting atmosphere.  With the switch on
(the default) the same step is neutral or damped, and dry mass, tracer mass and a uniform
tracer keep the budgets of the stage-held form.

``vertical_momentum_form="upwind"`` transports the wind vertically in an
advective form that creates kinetic energy; "mass_flux" uses continuity's flux.
"""
import argparse
import importlib.util
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
    SpectralCompressibleEulerModel, SpectralNHConfig,
    spectral_nh_slow_tendencies)
from legoesm.core.operators_3d import vertical_transport_mass_flux
from legoesm.grids.gaussian import sh_synthesis_3d, uv_from_vordiv_3d
from tests.atmosphere.nonhydrostatic.integration.test_spectral_nh_terrain_balance_2821 import (
    fp64_policy, measure, physical_fields, terrain_case)  # noqa: F401
from tests.atmosphere.nonhydrostatic.unit.test_spectral_nh import (
    t29_spectral_fixture, t29_spectral_grid_state, t29_with_mixing_ratio)

_PROBE = (Path(__file__).resolve().parents[4]
          / "scripts/validate/nh_steady_flow_growth.py")
_spec = importlib.util.spec_from_file_location("nh_steady_flow_growth", _PROBE)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _with_split(model, on=True):
    """Both corrections on (the default) or off (the old default)."""
    return SpectralCompressibleEulerModel(
        model.grid, model.height_coord, model.terrain_metric,
        model.config._replace(substep_horizontal_acoustic=on,
                              vertical_momentum_form="mass_flux" if on else "upwind"))


def test_the_default_is_the_corrected_core():
    cfg = SpectralNHConfig()
    assert cfg.substep_horizontal_acoustic is True
    assert cfg.vertical_momentum_form == "mass_flux"


def _max_rate(on, semi_implicit):
    core = probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="rest", noise=0.0,
        set=[f"substep_horizontal_acoustic={on}",
             f"semi_implicit_acoustic={semi_implicit}"]))
    _, mats = probe.step_matrices(core, 20.0)
    return max(probe.growth_rates(m, 20.0)[0][0] for m in mats)


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_rest_state_is_amplified_only_by_the_stage_held_split(semi_implicit):
    held, split = _max_rate(False, semi_implicit), _max_rate(True, semi_implicit)
    print("max growth rate [1/s] held / split:", semi_implicit, held, split)
    assert held > 1e-7
    assert split < 1e-5 * held


@pytest.mark.parametrize("semi_implicit", [False, True])
@pytest.mark.parametrize("nonflat", [False, True])
def test_mass_and_tracer_budgets(semi_implicit, nonflat):
    model, state = t29_spectral_fixture(semi_implicit, nonflat=nonflat)
    model = _with_split(model)
    _, q0 = t29_spectral_grid_state(model, state)
    state = t29_with_mixing_ratio(
        model.grid, model.height_coord, model.terrain_metric, state,
        q0.at[..., 1].set(0.01))
    out = state
    for _ in range(5):
        out = model.step(out, 1.0)
    dry = float(model.compute_dry_mass(out)) / float(model.compute_dry_mass(state)) - 1
    tracer = np.asarray(model.compute_tracer_mass(out)
                        / model.compute_tracer_mass(state)) - 1
    moved = float(jnp.max(jnp.abs(out.jrho_prime_hat.data - state.jrho_prime_hat.data)))
    assert moved > 1e-6
    assert abs(dry) < 1e-13 and np.all(np.abs(tracer) < 1e-13), (dry, tracer)
    np.testing.assert_allclose(
        t29_spectral_grid_state(model, out)[1][..., 1], 0.01, rtol=0, atol=1e-12)


@pytest.mark.parametrize("semi_implicit", [False, True])
@pytest.mark.parametrize("case", ["dry_hill", "moist_mountain"])
def test_both_splits_have_the_same_tendency(semi_implicit, case):
    """They differ only in how the step is split: O(dt^2) per step.  A term
    missing, doubled or of the wrong sign would leave an O(dt) difference.  The
    moist state carries vapour and cloud water, which enter the pressure force."""
    fields = ["vor_hat", "div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat"]
    if case == "dry_hill":
        model, state = terrain_case(semi_implicit=semi_implicit, moving=True)
    else:
        model, state = t29_spectral_fixture(semi_implicit, nonflat=True)
        fields.append("tracers_hat")
    held, split = (SpectralCompressibleEulerModel(
        model.grid, model.height_coord, model.terrain_metric,
        model.config._replace(substep_horizontal_acoustic=on)) for on in (False, True))

    def gap(dt):
        a, b = held.step(state, dt), split.step(state, dt)
        return np.array([jnp.max(jnp.abs(getattr(a, f).data - getattr(b, f).data))
                         for f in fields])

    coarse, fine = gap(0.2), gap(0.1)
    print("difference of one step, dt 0.2 / 0.1 s:", case, semi_implicit, coarse, fine)
    assert np.all(fine > 0) and np.all(fine < 0.3 * coarse)


def test_rest_over_a_hill_stays_at_rest():
    model, state = terrain_case(21, 2000.0)
    held = measure(_with_split(model, on=False), state)
    split = measure(_with_split(model), state)
    print("held", held["max_abs_u"], "split", split["max_abs_u"])
    assert split["max_abs_u"] < 2.0 * held["max_abs_u"] + 1e-6
    assert abs(split["relative_mass_change"]) < 1e-13


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_gradient_through_the_full_split(semi_implicit):
    model, state = terrain_case(semi_implicit=semi_implicit, moving=True)
    model = _with_split(model)

    def loss(scale):
        out = model.step(state._replace(theta_prime_hat=state.theta_prime_hat.replace(
            data=scale * state.theta_prime_hat.data)), 6.0)
        u, v, w, _, _ = physical_fields(model, out)
        return jnp.mean(u * u + v * v) + jnp.mean(w * w)

    grad, eps = jax.grad(loss)(1.0), 1e-4
    fd = (loss(1.0 + eps) - loss(1.0 - eps)) / (2 * eps)
    assert jnp.abs(grad) > 0
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-8)


def _energy_rate_of_the_split(dt):
    """Total-energy change [W/m^2] of one step of a balanced 20 m/s flow, the
    sound-loop split minus the stage-held one (T10, 10 levels)."""
    rates = []
    for on in (False, True):
        core = probe.Spectral(argparse.Namespace(
            size=10, nlev=10, u0=20.0, ic="balanced", noise=0.0,
            set=[f"substep_horizontal_acoustic={on}"]))
        e = [core.sample(x)["E"] for x in (core.state0, core.model.step(core.state0, dt))]
        rates.append(float((e[1] - e[0]) / dt / jnp.sum(core.grid.grid_area)))
    return rates[1] - rates[0]


def test_known_energy_gain_of_the_sound_loop_split_is_first_order_in_dt():
    """KNOWN non-conservation of the default (no energy fixer in this core):
    pinned so that it cannot grow unnoticed."""
    coarse, fine = _energy_rate_of_the_split(5.0), _energy_rate_of_the_split(2.5)
    print("energy gain of the split [W/m2], dt 5 / 2.5 s:", coarse, fine)
    assert abs(coarse) < 0.015
    assert abs(fine) < 0.6 * abs(coarse)


def _vertical_ke_source(form):
    """``(source, exchange)`` [W/m^2]: rho v.(vertical transport of v) + KE
    drho/dt of the vertical mass flux, and the size of its first part."""
    model, state = t29_spectral_fixture(True)
    cfg, grid, hc = model.config._replace(vertical_momentum_form=form), model.grid, model.height_coord
    still = state._replace(w_hat=state.w_hat.replace(data=0.0 * state.w_hat.data))

    def wind(x):
        uc, vc = uv_from_vordiv_3d(grid, x.vor_hat.data, x.div_hat.data)
        return jnp.stack([uc, vc]) / grid.cos_lat[:, None, None]

    with_w, without = (wind(spectral_nh_slow_tendencies(
        x, grid, hc, model.terrain_metric, cfg)) for x in (state, still))
    v = wind(state)
    rho = hc.rho_ref + sh_synthesis_3d(grid, state.jrho_prime_hat.data)
    flux = jnp.pad(0.5 * (rho[..., :-1] + rho[..., 1:])
                   * sh_synthesis_3d(grid, state.w_hat.data)[..., 1:-1],
                   ((0, 0), (0, 0), (1, 1)))
    drho_dz = flux[..., 1:] - flux[..., :-1]              # drho/dt * dz
    work = jnp.sum(rho * hc.dz * v * (with_w - without), axis=(0, -1))
    source = work + jnp.sum(0.5 * v ** 2 * drho_dz, axis=(0, -1))
    mean = lambda f: float(jnp.sum(grid.grid_area * f) / jnp.sum(grid.grid_area))  # noqa: E731
    return mean(source), mean(jnp.abs(work))


def test_vertical_momentum_form_conserves_kinetic_energy():
    """Exact in the column (next test); here what the spectral truncation of a
    tendency leaves, on a state rough up to the cutoff (measured 4e-5)."""
    (upwind, scale), (flux_form, _) = (_vertical_ke_source(f) for f in ("upwind", "mass_flux"))
    print("KE source [W/m2] upwind / mass flux:", upwind, flux_form, "exchange", scale)
    assert abs(flux_form) < 1e-4 * abs(upwind)


def test_column_kernel_conserves_momentum_and_kinetic_energy():
    key = jax.random.split(jax.random.PRNGKey(3), 3)
    u, flux = jax.random.normal(key[0], (5, 12)), jax.random.normal(key[1], (5, 11))
    mass = 1.0 + jax.random.uniform(key[2], (5, 12))
    dmass = jnp.diff(jnp.pad(flux, ((0, 0), (1, 1))), axis=-1)
    dudt = vertical_transport_mass_flux(u, flux, mass)
    np.testing.assert_allclose(jnp.sum(mass * dudt + u * dmass, -1), 0.0, atol=1e-13)
    np.testing.assert_allclose(
        jnp.sum(mass * u * dudt + 0.5 * u ** 2 * dmass, -1), 0.0, atol=1e-13)


def _ws(model, **kw):
    return SpectralCompressibleEulerModel(
        model.grid, model.height_coord, model.terrain_metric,
        model.config._replace(outer_integrator="ws_rk3", **kw))


def _balanced_core(integrator, semi_implicit=False, *, theta_transport=None):
    settings = [f"outer_integrator={integrator}",
                f"semi_implicit_acoustic={semi_implicit}", "n_acoustic_substeps=12"]
    if theta_transport is not None:
        settings.append(f"theta_vertical_transport={theta_transport}")
    return probe.Spectral(argparse.Namespace(
        size=10, nlev=10, u0=20.0, ic="balanced", noise=0.0, set=settings))


def _after(core, dt, t_end=100.0):
    s = core.state0
    for _ in range(round(t_end / dt)):
        s = core.model.step(s, dt)
    return s


def test_ws_rk3_has_no_first_order_slow_fast_error():
    """Halving the step barely moves the ws_rk3 solution of a balanced flow; the
    once-per-stage form (ssp_rk3, the default) moves at first order."""
    moved = {}
    for integrator in ("ssp_rk3", "ws_rk3"):
        core = _balanced_core(integrator)
        a, b = _after(core, 5.0), _after(core, 2.5)
        moved[integrator] = float(jnp.linalg.norm(a.w_hat.data - b.w_hat.data))
    print("change of w under a halved step:", moved)
    assert moved["ssp_rk3"] > 0.05              # the control moves (measured 0.15)
    assert moved["ws_rk3"] < 0.1 * moved["ssp_rk3"]


def _balanced_energy_rates(dt, semi_implicit, *, theta_transport=None):
    rates = {}
    for integrator in ("ssp_rk3", "ws_rk3"):
        core = _balanced_core(integrator, semi_implicit, theta_transport=theta_transport)
        e = [core.sample(x)["E"] for x in (core.state0, core.model.step(core.state0, dt))]
        rates[integrator] = float((e[1] - e[0]) / dt / jnp.sum(core.grid.grid_area))
    print("energy rate of one step [W/m2]:", dt, theta_transport, rates)
    return rates


@pytest.mark.parametrize("semi_implicit", [False, True])
@pytest.mark.parametrize("dt", [5.0, 2.5])
def test_ws_rk3_gains_less_energy_with_centred_theta(dt, semi_implicit):
    """Keep the former form's signed gain assertion: changing theta transport
    changes this discretisation error's sign, so it is not a default contract.
    """
    rates = _balanced_energy_rates(dt, semi_implicit, theta_transport="centred")
    assert 0.0 < rates["ws_rk3"] < 0.8 * rates["ssp_rk3"]


@pytest.mark.parametrize("semi_implicit", [False, True])
@pytest.mark.parametrize("dt", [5.0, 2.5])
def test_upwind3_ws_rk3_has_less_absolute_one_step_energy_error(dt, semi_implicit):
    """With the default flux form both lose energy in the first step, with or
    without heat return. This ranks one step only, not a long integration.
    """
    assert SpectralNHConfig().theta_vertical_transport == "upwind3"
    rates = _balanced_energy_rates(dt, semi_implicit)
    assert rates["ssp_rk3"] < rates["ws_rk3"] < 0.0
    assert abs(rates["ws_rk3"]) < 0.8 * abs(rates["ssp_rk3"])


@pytest.mark.parametrize("semi_implicit", [False, True])
@pytest.mark.parametrize("nonflat", [False, True])
def test_ws_rk3_mass_and_tracer_budgets(semi_implicit, nonflat):
    model, state = t29_spectral_fixture(semi_implicit, nonflat=nonflat)
    model = _ws(model, n_acoustic_substeps=6)
    _, q0 = t29_spectral_grid_state(model, state)
    state = t29_with_mixing_ratio(
        model.grid, model.height_coord, model.terrain_metric, state,
        q0.at[..., 1].set(0.01))
    out = state
    for _ in range(5):
        out = model.step(out, 1.0)
    dry = float(model.compute_dry_mass(out)) / float(model.compute_dry_mass(state)) - 1
    tracer = np.asarray(model.compute_tracer_mass(out)
                        / model.compute_tracer_mass(state)) - 1
    assert float(jnp.max(jnp.abs(out.jrho_prime_hat.data - state.jrho_prime_hat.data))) > 1e-6
    assert abs(dry) < 1e-13 and np.all(np.abs(tracer) < 1e-13), (dry, tracer)
    np.testing.assert_allclose(
        t29_spectral_grid_state(model, out)[1][..., 1], 0.01, rtol=0, atol=1e-12)


def test_ws_rk3_transports_the_stage_states_mixing_ratios(monkeypatch):
    """Every ws_rk3 stage starts from time n; the tracers it moves must be those
    of the previous stage (WS3), not of time n (forward Euler)."""
    model, state = t29_spectral_fixture(False)
    model = _ws(model, n_acoustic_substeps=6)
    build, seen = model._build_se_functions, []

    def spy(physics_fn=None):
        slow, acoustic = build(physics_fn)

        def observed(s, *args, **kw):
            seen.append((s, kw["eval_state"], acoustic, args))
            return acoustic(s, *args, **kw)

        return slow, observed

    monkeypatch.setattr(model, "_build_se_functions", spy)
    with jax.disable_jit():
        model.step(state, 1.0)
    assert len(seen) == 3
    start = seen[0][0]
    for s, ev, _, _ in seen:
        np.testing.assert_array_equal(s.tracers_hat.data, start.tracers_hat.data)
    for s, ev, _, _ in seen[1:]:
        assert float(jnp.max(jnp.abs(ev.tracers_hat.data - s.tracers_hat.data))) > 0.0
    # and the update moves what eval_state carries: no tracer at time n, some at
    # the evaluation state, gives a transport increment
    s, ev, acoustic, args = seen[2]
    empty = s._replace(tracers_hat=s.tracers_hat.replace(data=0.0 * s.tracers_hat.data))
    out = acoustic(empty, *args, eval_state=ev)
    assert float(jnp.max(jnp.abs(out.tracers_hat.data))) > 0.0


def test_ws_rk3_is_recognised_in_any_case():
    model, _ = t29_spectral_fixture(False)
    upper = SpectralCompressibleEulerModel(
        model.grid, model.height_coord, model.terrain_metric,
        model.config._replace(outer_integrator="WS_RK3", n_acoustic_substeps=6))
    assert upper._se_config().slow_in_acoustic
    with pytest.raises(ValueError, match="substep_horizontal_acoustic"):
        SpectralCompressibleEulerModel(
            model.grid, model.height_coord, model.terrain_metric,
            upper.config._replace(substep_horizontal_acoustic=False))


def test_ws_rk3_steps_a_complex64_state():
    model, state = t29_spectral_fixture(False)
    model = _ws(model, n_acoustic_substeps=6)
    low = jax.tree.map(lambda x: x.astype(jnp.complex64) if jnp.iscomplexobj(x) else x, state)
    out = model.step(low, 1.0)
    assert bool(jnp.all(jnp.isfinite(out.vor_hat.data)))


def test_gradient_through_ws_rk3():
    model, state = terrain_case(semi_implicit=False, moving=True)
    model = _ws(model, n_acoustic_substeps=24)

    def loss(scale):
        out = model.step(state._replace(theta_prime_hat=state.theta_prime_hat.replace(
            data=scale * state.theta_prime_hat.data)), 6.0)
        u, v, w, _, _ = physical_fields(model, out)
        return jnp.mean(u * u + v * v) + jnp.mean(w * w)

    grad, eps = jax.grad(loss)(1.0), 1e-4
    fd = (loss(1.0 + eps) - loss(1.0 - eps)) / (2 * eps)
    assert jnp.abs(grad) > 0
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-8)


def test_stage_held_columns_are_refused_under_ws_rk3():
    """They would not take the slow tendency, which would be lost."""
    model, _ = t29_spectral_fixture(False)
    with pytest.raises(ValueError, match="substep_horizontal_acoustic"):
        _ws(model, substep_horizontal_acoustic=False, n_acoustic_substeps=6)


def test_unknown_vertical_momentum_form_is_refused():
    model, state = t29_spectral_fixture(True)
    with pytest.raises(ValueError, match="vertical_momentum_form"):
        spectral_nh_slow_tendencies(
            state, model.grid, model.height_coord, model.terrain_metric,
            model.config._replace(vertical_momentum_form="upwnd"))
