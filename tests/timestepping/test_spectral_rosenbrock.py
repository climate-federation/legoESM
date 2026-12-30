"""Order and non-vacuous linear stability checks for the optional method."""
import jax
import jax.numpy as jnp
import numpy as np
from legoesm.timestepping.semi_implicit import rosenbrock3_step, ROSENBROCK3_GAMMA
from legoesm.timestepping.ssp_rk3 import ssp_rk3_step


def test_zero_operator_recovers_ssprk3_and_equilibrium():
    f = lambda y: -y-y*y
    y = jnp.array([.2, .5], dtype=jnp.float64)
    step = lambda x: rosenbrock3_step(x, f, .1, jnp.zeros_like, lambda x: x)
    np.testing.assert_allclose(jax.jit(step)(y), ssp_rk3_step(y, f, .1), atol=2.e-16)
    np.testing.assert_array_equal(step(jnp.zeros_like(y)), jnp.zeros_like(y))
    gradient = jax.grad(lambda x: jnp.sum(step(x)))(y)
    assert np.isfinite(gradient).all() and np.all(np.abs(gradient) > .1)


def test_linear_stability_and_explicit_negative_control():
    gamma = ROSENBROCK3_GAMMA
    for z in [1j*.1, 1j*3, 1j*10, 1j*100, -100.]:
        y = jnp.asarray(1.+0j, dtype=jnp.complex128)
        actual = rosenbrock3_step(y, lambda x: z*x, 1., lambda x: z*x,
                                  lambda x: x/(1-gamma*z))
        expected = (1+(1-2*gamma)*z)/(1-gamma*z)**2
        np.testing.assert_allclose(actual, expected, atol=8.e-14)
        assert abs(actual) <= 1.+1.e-14
    assert abs(ssp_rk3_step(y, lambda x: 10j*x, 1.)) > 1.


def test_second_order_with_inexact_jacobian():
    f = lambda y: -y-y*y
    errors = []
    for count in [16, 32, 64]:
        dt = 1./count
        step = lambda x: rosenbrock3_step(x, f, dt, lambda v: -3*v,
                                         lambda v: v/(1+3*ROSENBROCK3_GAMMA*dt))
        result = jax.lax.fori_loop(0, count, lambda _, x: step(x), jnp.asarray(.5))
        exact = .5*np.exp(-1)/(1+.5*(1-np.exp(-1)))
        errors.append(abs(float(result)-exact))
    assert min(np.log2(np.array(errors[:-1])/errors[1:])) > 1.9
