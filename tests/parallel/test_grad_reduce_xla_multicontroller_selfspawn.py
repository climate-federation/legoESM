"""The data-parallel gradient mean over an XLA collective (``grad_reduce="xla"``).

sfno_full averages its gradient ON THE DEVICES (NCCL on GPU) instead of
through host-staged mpi4jax (user decision 2026-11-10).  Three OS processes,
one CPU device each, joined by ``jax.distributed`` (gloo collectives) AND by
MPI, as the trainer runs them.  Each rank checks:

- the XLA mean equals the float64 numpy mean of every rank's gradient and the
  mpi4jax mean, to ``2 (n - 1) eps sum_r |g_r|`` elementwise (VOTED 3-0);
- the XLA path never calls mpi4jax (``global_sum_mpi`` is replaced by a raiser
  for those calls), so a switch that is ignored fails here;
- the gradient-access gate given ``grad_reduce="xla"`` runs the same path;
- two training-loop steps (MPI flag, XLA gradient mean, MPI loss mean)
  never send the gradient through mpi4jax and leave bit-identical replicas.

DUAL-USE FILE: under pytest it launches ``mpiexec -n 3`` on ITSELF.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

N_PROC = 3


def _grad(rank: int):
    import numpy as np
    rng = np.random.default_rng(100 + rank)
    return {"a": rng.standard_normal((3, 5)) * 10.0 ** rng.integers(-3, 3, (3, 5)),
            "b": rng.standard_normal(7).astype(np.float32),
            "n": np.int64(rank)}


def _worker(rank: int, size: int, port: int) -> int:
    import jax

    jax.distributed.initialize(coordinator_address=f"localhost:{port}",
                               num_processes=size, process_id=rank)
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    from mpi4py import MPI

    import legoesm.parallel.reductions as red
    from legoesm.training.data_parallel import all_reduce_grad_mean

    assert MPI.COMM_WORLD.Get_size() == size == jax.process_count()
    real_sum = red.global_sum_mpi

    def _no_mpi(*a, **k):
        raise AssertionError("grad_reduce='xla' called mpi4jax global_sum_mpi")

    g = jax.tree_util.tree_map(jnp.asarray, _grad(rank))
    every = [_grad(r) for r in range(size)]
    eps = {"a": np.finfo(np.float64).eps, "b": np.finfo(np.float32).eps}

    red.global_sum_mpi = _no_mpi
    try:
        x = all_reduce_grad_mean(g, size, grad_reduce="xla")
    finally:
        red.global_sum_mpi = real_sum
    m = all_reduce_grad_mean(g, size, grad_reduce="mpi")
    for k in ("a", "b"):
        assert x[k].dtype == g[k].dtype, (k, x[k].dtype)
        ref = np.mean([np.asarray(e[k], np.float64) for e in every], axis=0)
        mag = np.sum([np.abs(np.asarray(e[k], np.float64)) for e in every], axis=0)
        # Each path's summation error is <= (n - 1) eps sum_r |g_r|; the
        # scaling by 1/n rounds once more (<= eps |mean|) on each side.
        bound = 2 * (size - 1) * eps[k] * mag / size + 2 * eps[k] * np.abs(ref)
        for name, got in (("numpy", ref), ("mpi", np.asarray(m[k]))):
            d = np.abs(np.asarray(x[k], np.float64) - got)
            assert np.all(d <= bound), (k, name, float(d.max()))
    assert int(x["n"]) == rank, "an integer leaf must pass through untouched"
    try:   # a rank count that disagrees with the JAX processes is refused
        all_reduce_grad_mean(g, 1, grad_reduce="xla")
        raise AssertionError("num_processes=1 over 3 JAX processes was accepted")
    except RuntimeError as e:
        assert "process_count" in str(e), e

    from legoesm.ml.training import TrainingConfig, create_optimizer, make_lr_schedule
    from legoesm.training.inert_params import gradient_access_gate
    tc = TrainingConfig(lr=1e-2, optimizer="adamw", warmup_steps=4,
                        total_steps=40, weight_decay=0.1, grad_clip_norm=1.0)
    opt = create_optimizer(tc)
    p = {"w": jnp.array([0.5, -0.2, 0.8]), "a": jnp.array([1.5, 0.4, 0.9])}
    xs = jnp.array([0.3, -0.7, 1.1]) * (1.0 + rank)

    def loss(p, x):
        return jnp.sum((p["a"] * jnp.tanh(p["w"] * x) - 1.0) ** 2)

    red.global_sum_mpi = _no_mpi
    try:
        rep = gradient_access_gate([(jax.value_and_grad(loss), xs)] * 10,
                                   [p, opt.init(p)], opt, make_lr_schedule(tc),
                                   optimizer_name="adamw", num_processes=size,
                                   grad_reduce="xla")
    finally:
        red.global_sum_mpi = real_sum
    assert rep["k"] == 4, rep["k"]

    # Two real training steps through the loop: mpi4jax flag MIN, the XLA
    # gradient mean, the mpi4jax loss mean, in that order on every rank.  Only
    # the scalar loss may go through mpi4jax; replicas stay bit-identical.
    from legoesm.training.data_parallel import mpi_data_parallel_training_loop

    def _scalar_only(x, *a, **k):
        if np.size(x) > 1:
            raise AssertionError("training step sent the gradient via mpi4jax")
        return real_sum(x, *a, **k)

    red.global_sum_mpi = _scalar_only
    try:
        p, _, hist = mpi_data_parallel_training_loop(
            loss, p, opt.init(p), opt, [xs, 0.5 * xs], 1, size,
            grad_reduce="xla")
    finally:
        red.global_sum_mpi = real_sum
    assert all(np.isfinite(h) for h in hist), hist
    flat = np.concatenate([np.asarray(v).ravel() for v in jax.tree.leaves(p)])
    every_p = MPI.COMM_WORLD.allgather(flat)
    assert all(np.array_equal(every_p[0], q) for q in every_p), "replicas differ"
    print(f"rank{rank}: XLA GRAD MEAN OK", flush=True)
    return 0


@pytest.mark.skipif(shutil.which("mpiexec") is None,
                    reason="mpiexec (MPI launcher) not available")
def test_xla_grad_mean_matches_mpi_and_numpy_and_skips_mpi():
    from multihost_harness import run_federated

    repo_root = Path(__file__).resolve().parents[2]
    pkg_path = os.pathsep.join(
        str(p) for p in sorted((repo_root / "packages").glob("*")) if p.is_dir())
    existing = os.environ.get("PYTHONPATH", "")
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env.pop("XLA_FLAGS", None)   # one CPU device per process
    env["PYTHONPATH"] = (pkg_path + os.pathsep + str(repo_root / "src")
                         + (os.pathsep + existing if existing else ""))

    def build_cmd(_rank, port):
        return ["mpiexec", "-n", str(N_PROC), "-x", "JAX_PLATFORMS",
                "-x", "PYTHONPATH", "-x", f"LEGOESM_COORD_PORT={port}",
                sys.executable, str(Path(__file__).resolve()), "worker"]

    rcs, outs = run_federated(build_cmd, n_proc=1, env=env, timeout_s=420)
    assert rcs[0] == 0, f"mpiexec exited {rcs[0]}\n{outs[0][-6000:]}"
    assert outs[0].count("XLA GRAD MEAN OK") == N_PROC, outs[0][-6000:]


if __name__ == "__main__":
    raise SystemExit(_worker(int(os.environ["OMPI_COMM_WORLD_RANK"]),
                             int(os.environ["OMPI_COMM_WORLD_SIZE"]),
                             int(os.environ["LEGOESM_COORD_PORT"])))
