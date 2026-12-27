"""Synthesis packing is injective; declaring it preserves values and AD."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import os
import json
import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from legoesm.grids import gaussian as gg


@pytest.mark.parametrize('n,n_lat', [(5, 9), (5, 10), (63, 96)])
@pytest.mark.parametrize('parity_flip', [False, True])
def test_synthesis_unique_scatter_value_and_gradient(n, n_lat, parity_flip):
    # Public grids require even latitude counts. The odd kernel arm is
    # exercised with a sliced matrix and the same valid triangular modes.
    grid = gg.create_gaussian_grid(n, n_lat=n_lat if n_lat % 2 == 0 else n_lat+1)
    ms, ls, P = grid.ms, grid.ls, grid.Pnm[:n_lat]
    nlev = 32 if n == 63 else 2
    coeffs = jnp.arange(ms.size*nlev, dtype=jnp.float64).reshape(-1, nlev) / 100.
    coeffs = coeffs * (1. + 0.3j)
    diff = np.asarray(ls) - np.asarray(ms)
    indices = np.stack([((diff + int(parity_flip)) & 1), np.asarray(ms), diff//2], -1)
    assert np.unique(indices, axis=0).shape[0] == ms.size

    def old(c):
        # Exact pre-fix contraction, including its non-unique scatter hint.
        if n_lat % 2 == 0:
            mat, parity, slot = gg._flat_to_sym(P, ms, ls, n, parity_flip=parity_flip)
            dense = jnp.zeros((2, n+1, n//2+1, nlev), dtype=c.dtype)
            dense = dense.at[parity, ms, slot, :].set(c)
            eo = gg._legendre_contract('pmnl,pmnv->plmv', mat, dense, False)
            return jnp.concatenate([eo[0]+eo[1], (eo[0]-eo[1])[::-1]], 0)
        dense = jnp.zeros((n+1, n+1, nlev), dtype=c.dtype).at[ms, ls, :].set(c)
        return gg._legendre_contract('mnl,mnv->lmv', gg._flat_to_bym(P, ms, ls, n), dense, False)

    def new(c):
        return gg._synthesis_legendre_gemm(P, c, ms, ls, n, parity_flip=parity_flip)

    old_compiled = jax.jit(old).lower(coeffs).compile()
    new_compiled = jax.jit(new).lower(coeffs).compile()
    old_value, new_value = old_compiled(coeffs), new_compiled(coeffs)
    np.testing.assert_array_equal(old_value, new_value)
    objective = lambda fn, c: jnp.sum(jnp.abs(fn(c))**2)
    old_grad = jax.jit(jax.grad(lambda c: objective(old, c)))(coeffs)
    new_grad = jax.jit(jax.grad(lambda c: objective(new, c)))(coeffs)
    np.testing.assert_array_equal(old_grad, new_grad)
    assert np.max(np.abs(np.asarray(new_grad))) > 0
    # A missing optimization declaration is detected even though values match.
    assert 'unique_indices=True' in str(jax.make_jaxpr(new)(coeffs))
    if os.environ.get('WB_SCATTER_HLO_DIR'):
        out = Path(os.environ['WB_SCATTER_HLO_DIR'])
        out.mkdir(parents=True, exist_ok=True)
        texts = {'old': old_compiled.as_text(), 'new': new_compiled.as_text()}
        stem = f'T{n}_lat{n_lat}_flip{int(parity_flip)}'
        for arm, hlo in texts.items():
            (out/f'{stem}_{arm}.hlo').write_text(hlo)
        record = dict(n_max=n, n_lat=n_lat, nlev=nlev, parity_flip=parity_flip,
                      backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
                      while_nodes={arm: hlo.count(' while(') for arm, hlo in texts.items()},
                      value_parity='array_equal', gradient_parity='array_equal',
                      byte_value_parity=np.asarray(old_value).tobytes() == np.asarray(new_value).tobytes(),
                      byte_gradient_parity=np.asarray(old_grad).tobytes() == np.asarray(new_grad).tobytes(),
                      probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      gaussian_sha256=hashlib.sha256(Path(gg.__file__).read_bytes()).hexdigest(),
                      gaussian_path=str(Path(gg.__file__).resolve()),
                      runtime_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      date_utc=datetime.now(timezone.utc).isoformat(), job=os.environ.get('SLURM_JOB_ID'))
        (out/f'{stem}.json').write_text(json.dumps(record, indent=2))
        print('SYNTHESIS_PARITY_AND_LOWERING', json.dumps(record), flush=True)
        if jax.default_backend() == 'gpu' and n == 63:
            assert record['while_nodes']['old'] > record['while_nodes']['new']
