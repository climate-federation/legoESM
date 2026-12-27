"""Spectral NH core with the horizontal acoustics in the substeps (#2823).

``substep_horizontal_acoustic=False`` holds the horizontal pressure force and
mass divergence over each RK stage while the vertical terms are substepped;
one linearised step then amplifies a resting atmosphere.  With the switch on
the same step is neutral or damped, and dry mass, tracer mass and a uniform
tracer keep the budgets of the stage-held form.
"""
import argparse
import importlib.util
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.spectral_nh import SpectralCompressibleEulerModel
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
    return SpectralCompressibleEulerModel(
        model.grid, model.height_coord, model.terrain_metric,
        model.config._replace(substep_horizontal_acoustic=on))


def _max_rate(on, semi_implicit):
    core = probe.Spectral(argparse.Namespace(
        size=21, nlev=10, u0=20.0, ic="rest", noise=0.0, vertical_advection="model",
        set=[f"substep_horizontal_acoustic={on}",
             f"semi_implicit_acoustic={semi_implicit}"]))
    _, mats = probe.step_matrices(core, 20.0)
    return max(probe.growth_rates(m, 20.0)[0][0] for m in mats)


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_rest_state_is_amplified_only_by_the_stage_held_split(semi_implicit):
    held, split = _max_rate(False, semi_implicit), _max_rate(True, semi_implicit)
    print("max growth rate [1/s] held / split:", semi_implicit, held, split)
    assert held > 1e-6
    assert split < 1e-3 * held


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
def test_both_splits_have_the_same_tendency(semi_implicit):
    """They differ only in how the step is split: O(dt^2) per step."""
    model, state = terrain_case(semi_implicit=semi_implicit, moving=True)
    split = _with_split(model)

    def gap(dt):
        a, b = model.step(state, dt), split.step(state, dt)
        change = [jnp.max(jnp.abs(getattr(a, f).data - getattr(state, f).data))
                  for f in ("vor_hat", "div_hat", "jrho_prime_hat")]
        diff = [jnp.max(jnp.abs(getattr(a, f).data - getattr(b, f).data))
                for f in ("vor_hat", "div_hat", "jrho_prime_hat")]
        return np.array(diff) / np.array(change)

    coarse, fine = gap(0.2), gap(0.1)
    print("relative gap of one step", semi_implicit, coarse, fine)
    assert np.all(coarse < 0.1) and np.all(fine < 0.7 * coarse)


def test_rest_over_a_hill_stays_at_rest():
    model, state = terrain_case(21, 2000.0)
    held, split = measure(model, state), measure(_with_split(model), state)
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
