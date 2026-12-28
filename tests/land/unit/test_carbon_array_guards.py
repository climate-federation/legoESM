"""Existing concrete guards reject any bad array element; traced values work."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.carbon.config import (
    CarbonConfig, is_concrete, validate_som_transfer_fractions,
)
from legoesm.land.carbon.carbon_cycle import perennial_frost_protection
from tests.land.unit.test_carbon_column_params import carbon_step, NCOL
from tests.land.unit.test_carbon_cycle import _make_carbon_state

# Each pre-existing forward guard, its valid interior, and both bad endpoints
# where applicable; no new range is imposed on the 18 requested parameters.
CASES = [
    ('f_active_to_slow', 0.3, [-0.1, 1.1]),
    ('f_slow_to_passive', 0.3, [-0.1, 1.1]),
    ('cwd_humification_eff', 0.3, [-0.1, 1.1]),
    ('som_freeze_width_K', 2.0, [0.0, -1.0]),
    ('som_freeze_floor', 0.1, [-0.1, 1.0]),
    ('r_maint_floor_frac', 0.1, [-0.1, 1.1]),
    ('nsc_reserve_days', 10.0, [0.0, -1.0]),
    ('dormancy_transition_width_K', 2.0, [0.0, -1.0]),
    ('permafrost_frozen_fraction_width', 0.1, [0.0, -0.1]),
    ('permafrost_protection_min', 0.3, [0.0, 1.1]),
    ('permafrost_frozen_fraction_threshold', 0.6, [0.0, 1.0]),
    ('leaf_c_resorption_frac', 0.1, [-0.1, 1.1]),
    ('leaf_bootstrap_frac', 0.1, [-0.1]),
    ('leaf_bootstrap_lai', 0.5, [-0.1]),
]


def guarded(name, value):
    cfg = CarbonConfig(scheme='differland', nsc_gated_respiration=True,
                       cold_deciduous=True, cold_deciduous_dormancy=True)
    cfg = cfg._replace(**{name: value})
    if name.startswith('permafrost'):
        return perennial_frost_protection(jnp.full(NCOL, 0.7), cfg)
    return carbon_step(_make_carbon_state((NCOL,)), cfg, 180.0)


@pytest.mark.parametrize('kind', ['python', 'numpy', 'jax'])
def test_is_concrete_arrays_and_traces(kind):
    value = 0.3 if kind == 'python' else (
        np.array([0.2, 0.3, 0.4]) if kind == 'numpy' else jnp.array([0.2, 0.3, 0.4]))
    assert is_concrete(value)
    assert is_concrete(np.array([np.nan, 0.3]))  # concreteness is not validity
    assert not jax.jit(lambda x: jnp.asarray(is_concrete(x)))(jnp.ones(3))
    if kind == 'jax':
        assert not jax.jit(lambda: jnp.asarray(is_concrete(value)))()


@pytest.mark.parametrize('name,valid,invalid', CASES)
@pytest.mark.parametrize('kind', ['scalar', 'numpy', 'jax'])
def test_existing_guards_elementwise(name, valid, invalid, kind):
    def make(x):
        if kind == 'scalar':
            return x
        a = np.array([valid, valid, x])
        return jnp.asarray(a) if kind == 'jax' else a

    guarded(name, make(valid))
    for bad in invalid:
        with pytest.raises(ValueError, match=name):
            guarded(name, make(bad))


def test_mixed_tracer_does_not_hide_concrete_violation():
    # One traced fraction must not bypass the check of another concrete one.
    def run(x):
        validate_som_transfer_fractions(x, np.array([0.3, 1.5, 0.3]), 0.3)
        return x
    with pytest.raises(ValueError, match='f_slow_to_passive'):
        jax.jit(run)(jnp.full(3, 0.3))


def test_is_concrete_eager_autodiff():
    """Eager AD comparison primals remain checkable; never host-convert values."""
    assert is_concrete(jnp.ones(3))
    for shape in ((), (3,)):
        x = jnp.ones(shape)

        def loss(value):
            assert is_concrete(value)
            return jnp.sum(value * value)

        np.testing.assert_array_equal(jax.grad(loss)(x), 2 * x)
        _, tangent = jax.jvp(loss, (x,), (jnp.ones_like(x),))
        np.testing.assert_array_equal(tangent, 2 * jnp.sum(x))


@pytest.mark.parametrize('name,valid,invalid', CASES)
def test_existing_guards_eager_autodiff(name, valid, invalid):
    """Preserve eager grad/jvp for valid inputs AND eager bound enforcement."""
    def loss(value):
        output = guarded(name, value)
        return sum(jnp.sum(a) for a in jax.tree.leaves(output))

    for shape in ((), (NCOL,)):
        x = jnp.full(shape, valid)
        gradient = jax.grad(loss)(x)
        _, tangent = jax.jvp(loss, (x,), (jnp.ones_like(x),))
        assert np.all(np.isfinite(gradient)) and np.isfinite(tangent)
        for bad in invalid:
            bad_x = jnp.asarray(bad) if not shape else x.at[-1].set(bad)
            with pytest.raises(ValueError, match=name):
                jax.grad(loss)(bad_x)
            with pytest.raises(ValueError, match=name):
                jax.jvp(loss, (bad_x,), (jnp.ones_like(bad_x),))
