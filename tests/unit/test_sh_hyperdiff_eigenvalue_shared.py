"""The 2-D and 3-D explicit spectral hyperdiffusion share one damping /
eigenvalue definition (audit 2a: the DUP pair in grids/gaussian.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids import gaussian as G

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


def test_eigenvalue_closed_form_and_2d_3d_share_it(monkeypatch):
    grid = G.create_gaussian_grid(n_max=10)
    n = np.asarray(grid.ls, dtype=np.float64)
    np.testing.assert_allclose(G.sh_laplacian_eigenvalue(grid), n * (n + 1) / grid.radius ** 2, rtol=1e-15)
    seen = []
    real = G._hyperdiff_damping
    monkeypatch.setattr(G, "_hyperdiff_damping", lambda *a: seen.append(1) or real(*a))
    c = jnp.ones(n.shape[0], jnp.complex128)
    d2 = G.spectral_hyperdiffusion(grid, c, 1e10, 2)
    d3 = G.spectral_hyperdiffusion_3d(grid, jnp.stack([c, c], -1), 1e10, 2)
    assert seen == [1, 1]
    assert np.array_equal(np.asarray(d3[:, 0]), np.asarray(d2))


def _legacy(grid, coeffs, nu, order, three_d):
    """Former body of spectral_hyperdiffusion / _3d, verbatim."""
    a2 = grid.radius * grid.radius
    nn = grid.ls.astype(jnp.float64)
    eig = nn * (nn + 1.0) / a2
    damping = -nu * eig ** order
    damping = jnp.where(jnp.isfinite(damping), damping, 0.0)
    _rdt = jnp.float32 if coeffs.dtype == jnp.complex64 else jnp.float64
    return (damping[:, None] if three_d else damping).astype(_rdt) * coeffs


@pytest.mark.parametrize("cdt", ["complex64", "complex128"])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_each_caller_bitwise_equal_to_former_body(cdt, order):
    grid = G.create_gaussian_grid(n_max=12)
    n = grid.ls.shape[0]
    r = np.random.default_rng(order)
    c2 = jnp.asarray(r.standard_normal(n) + 1j * r.standard_normal(n), cdt)
    c3 = jnp.asarray(r.standard_normal((n, 3)) + 1j * r.standard_normal((n, 3)), cdt)
    for got, want in ((G.spectral_hyperdiffusion(grid, c2, 1e15, order), _legacy(grid, c2, 1e15, order, False)),
                      (G.spectral_hyperdiffusion_3d(grid, c3, 1e15, order), _legacy(grid, c3, 1e15, order, True))):
        assert got.dtype == want.dtype and got.weak_type == want.weak_type
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
