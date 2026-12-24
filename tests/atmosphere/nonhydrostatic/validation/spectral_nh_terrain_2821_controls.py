"""Deliberately failing controls, run separately; never production tests."""
from tests.atmosphere.nonhydrostatic.integration import test_spectral_nh_terrain_balance_2821 as probe
from legoesm.core.precision import PrecisionPolicy, set_policy
import jax


def test_missing_omega_fails_transport_test(monkeypatch):
    set_policy(PrecisionPolicy.fp64())
    original = probe.sn._acoustic_substeps_grid
    def omit(*args, **kwargs):
        kwargs.pop('terrain_projection', None)
        return original(*args, **kwargs)
    monkeypatch.setattr(probe.sn, '_acoustic_substeps_grid', omit)
    probe.test_cross_surface_acoustic_transport(False)


def test_stopped_derivative_fails_gradient_test(monkeypatch):
    set_policy(PrecisionPolicy.fp64())
    original = probe.sn.SpectralCompressibleEulerModel.step
    def detached(self, state, dt, *args, **kwargs):
        state = state._replace(theta_prime_hat=state.theta_prime_hat.replace(
            data=jax.lax.stop_gradient(state.theta_prime_hat.data)))
        return original(self, state, dt, *args, **kwargs)
    monkeypatch.setattr(probe.sn.SpectralCompressibleEulerModel, 'step', detached)
    probe.test_gradient_through_one_terrain_step(False)


def test_reference_exner_fails_energy_instrument_test(monkeypatch):
    set_policy(PrecisionPolicy.fp64())
    monkeypatch.setattr(probe, 'compute_exner_perturbation',
        lambda rho, theta, hc: rho * 0.0)
    probe.test_full_energy_uses_physical_height_and_eos()


def test_baseline_fails_initializer(monkeypatch):
    from tests.atmosphere.nonhydrostatic.validation.spectral_nh_terrain_2821_probe import baseline_module
    monkeypatch.setattr(probe, 'sn', baseline_module())
    probe.test_terrain_rest_initializer_uses_shared_physical_base()


def test_baseline_fails_three_level_guard(monkeypatch):
    from tests.atmosphere.nonhydrostatic.validation.spectral_nh_terrain_2821_probe import baseline_module
    monkeypatch.setattr(probe, 'sn', baseline_module())
    probe.test_terrain_requires_three_levels_but_flat_does_not()


def test_reversed_torque_fails_momentum_instrument(monkeypatch):
    original = probe.momentum_budget
    def reversed_torque(*args):
        aam, torque = original(*args)
        return aam, -torque
    monkeypatch.setattr(probe, 'momentum_budget', reversed_torque)
    probe.test_mountain_torque_sign_and_density_scaling()
