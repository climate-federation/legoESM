"""``conservation``: the grid-agnostic pieces of the angular momentum budget."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.core.conservation import (  # noqa: E402
    column_angular_momentum,
    log_mean_pressure,
    order_free_sum,
    return_angular_momentum,
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_the_missing_momentum_comes_back(dtype):
    """Zonal wind on a ring of columns, whose answer is ``sum m c u``."""
    rng = np.random.default_rng(0)
    mass = jnp.asarray(rng.uniform(1.0, 2.0, (50, 3)))
    wind = {"u": jnp.asarray(rng.normal(size=(50, 3)), dtype),
            "v": jnp.asarray(rng.normal(size=(50, 3)), dtype)}
    c = np.cos(np.linspace(-1.5, 1.5, 50))[:, None]
    turn = {"u": jnp.asarray(c), "v": jnp.zeros((50, 1))}

    def kinetic(w):
        return jnp.sum(mass * 0.5 * (w["u"] ** 2 + w["v"] ** 2), axis=1)
    have = column_angular_momentum(kinetic, wind, turn, 465.0)
    np.testing.assert_allclose(have, np.sum(mass * c * (np.asarray(wind["u"]) + 465.0 * c), 1),
                               rtol=1e-6 if dtype == jnp.float32 else 1e-14)
    missing = jnp.asarray(rng.normal(size=50))
    out = return_angular_momentum(kinetic, wind, turn, missing)
    assert out["u"].dtype == dtype
    np.testing.assert_array_equal(out["v"], wind["v"])
    speed = float(missing.sum() / jnp.sum(mass * c ** 2))
    np.testing.assert_allclose(out["u"] - wind["u"], speed * np.broadcast_to(c, (50, 3)),
                               atol=5e-7 if dtype == jnp.float32 else 1e-15)


def test_log_mean_pressure():
    p = jnp.asarray([1e5, 1e5, 1e5, 1e5])
    q = jnp.asarray([1e5, 99999.0, 9e4, 5e4])
    exact = np.array([1e5, *((p[1:] - q[1:]) / np.log(p[1:] / q[1:]))])
    np.testing.assert_allclose(log_mean_pressure(p, q), exact, rtol=1e-9)
    np.testing.assert_allclose(log_mean_pressure(q, p), log_mean_pressure(p, q), rtol=1e-15)
    check_grads(log_mean_pressure, (p / 1e5, q / 1e5), order=2)


def test_order_free_sum():
    """Same bits for any order and split, also across devices; the plain sum
    otherwise, in value and in gradient."""
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.normal(size=4096) * 10.0 ** rng.uniform(-6, 6, 4096))
    want = order_free_sum(x, 4096)
    assert abs(float(want - jnp.sum(x))) < 4096 ** 1.5 * 2.0 ** -53 * float(jnp.abs(x).max())
    for _ in range(5):
        assert float(order_free_sum(rng.permutation(x), 4096)) == float(want)
    split = jax.vmap(lambda y: order_free_sum(y, 4096, "d"), axis_name="d")
    for n in (2, 8, 64):
        np.testing.assert_array_equal(split(rng.permutation(x).reshape(n, -1)),
                                      np.full(n, float(want)))
    assert len({float(jnp.sum(jnp.asarray(rng.permutation(x)))) for _ in range(5)}) > 1
    np.testing.assert_array_equal(jax.grad(lambda y: order_free_sum(y, 4096))(x), jnp.ones(4096))
    assert float(order_free_sum(jnp.zeros(8), 8)) == 0.0
    # fp32: the sum of the ROUNDED terms must still fit the mantissa
    y = jnp.concatenate([jnp.full(99998, 167.75, jnp.float32), jnp.float32([1, 2])])
    order = jax.vmap(lambda z: order_free_sum(z, 100000, "d"), axis_name="d")
    n = jnp.arange(100000)
    splits = [order(jnp.stack([jnp.where(n < k, y, 0), jnp.where(n < k, 0, y)]))[0]
              for k in (99998, 99999)]
    assert float(splits[0]) == float(splits[1]) == float(order_free_sum(y, 100000))
