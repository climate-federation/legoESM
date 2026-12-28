"""sfno_full norm stats pooled over MPI ranks (WB mode sfno_full).

Run: ``srun --ntasks=2 python -m pytest tests/distributed/test_sfno_full_norm_stats_mpi.py``

Each rank holds a different shard of the training initial states; the stats
pooled through ``allgather_mpi`` (count / mean / M2, parallel-variance
formula) must equal the single-process float64 stats of the whole set.
"""
from __future__ import annotations

import pytest

pytest.importorskip("mpi4py")
pytest.importorskip("mpi4jax")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

COMM = MPI.COMM_WORLD
RANK, NPROC = COMM.Get_rank(), COMM.Get_size()


@pytest.mark.skipif(NPROC < 2, reason="needs >= 2 ranks")
def test_pooled_stats_equal_single_process(tmp_path_factory):
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state, compute_sfno_full_norm_stats)
    from legoesm.training.scale_build import wb_sfno_full_norm_stats
    from tests.ml.test_wb_sfno_full import NLEV, _ic

    grid, sigma = create_gaussian_grid(10), create_sigma_coordinate(NLEV)
    n = 2 * NPROC + 1                   # uneven shards: rank 0 holds one extra
    carries = [_ic(grid, k) for k in range(n)]
    whole = compute_sfno_full_norm_stats(
        [carry_to_spectral_state(c, grid) for c in carries], grid, sigma)
    # CONTIGUOUS shards, so the shard means differ and the pooled variance
    # needs the between-shard term (a strided split has equal shard means
    # here, which would let a pooling without that term pass).
    lo = 0 if RANK == 0 else 3 + 2 * (RANK - 1)
    mine = [(c, None, None) for c in carries[lo:lo + (3 if RANK == 0 else 2)]]
    out = tmp_path_factory.mktemp(f"r{RANK}")
    pooled = wb_sfno_full_norm_stats(mine, grid, sigma, out, checkpoint=None,
                                     rank=RANK, nproc=NPROC)
    np.testing.assert_allclose(np.asarray(pooled.mean), np.asarray(whole.mean),
                               rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(pooled.std), np.asarray(whole.std),
                               rtol=1e-10, atol=1e-15)
    assert (out / "norm_stats.npz").exists() == (RANK == 0)
