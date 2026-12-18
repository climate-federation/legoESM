"""Synthesis packing is injective; declaring it preserves values and AD."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids import gaussian as gg


@pytest.mark.parametrize('n_lat', [9, 10])
@pytest.mark.parametrize('parity_flip', [False, True])
def test_synthesis_unique_scatter_value_and_gradient(n_lat, parity_flip):
    n = 5
    # Public grids require even latitude counts. The odd kernel arm is
    # exercised with a sliced matrix and the same valid triangular modes.
    grid = gg.create_gaussian_grid(n, n_lat=10)
    ms, ls, P = grid.ms, grid.ls, grid.Pnm[:n_lat]
    coeffs = jnp.arange(ms.size * 2, dtype=jnp.float64).reshape(-1, 2) / 100.
    coeffs = coeffs * (1. + 0.3j)
    diff = np.asarray(ls) - np.asarray(ms)
    indices = np.stack([((diff + int(parity_flip)) & 1), np.asarray(ms), diff//2], -1)
    assert np.unique(indices, axis=0).shape[0] == ms.size

    def old(c):
        # Exact pre-fix contraction, including its non-unique scatter hint.
        if n_lat % 2 == 0:
            mat, parity, slot = gg._flat_to_sym(P, ms, ls, n, parity_flip=parity_flip)
            dense = jnp.zeros((2, n+1, n//2+1, 2), dtype=c.dtype)
            dense = dense.at[parity, ms, slot, :].set(c)
            eo = gg._legendre_contract('pmnl,pmnv->plmv', mat, dense, False)
            return jnp.concatenate([eo[0]+eo[1], (eo[0]-eo[1])[::-1]], 0)
        dense = jnp.zeros((n+1, n+1, 2), dtype=c.dtype).at[ms, ls, :].set(c)
        return gg._legendre_contract('mnl,mnv->lmv', gg._flat_to_bym(P, ms, ls, n), dense, False)

    def new(c):
        return gg._synthesis_legendre_gemm(P, c, ms, ls, n, parity_flip=parity_flip)

    np.testing.assert_array_equal(jax.jit(old)(coeffs), jax.jit(new)(coeffs))
    objective = lambda fn, c: jnp.sum(jnp.abs(fn(c))**2)
    old_grad = jax.jit(jax.grad(lambda c: objective(old, c)))(coeffs)
    new_grad = jax.jit(jax.grad(lambda c: objective(new, c)))(coeffs)
    np.testing.assert_array_equal(old_grad, new_grad)
    assert np.max(np.abs(np.asarray(new_grad))) > 0
    # A missing optimization declaration is detected even though values match.
    assert 'unique_indices=True' in str(jax.make_jaxpr(new)(coeffs))
