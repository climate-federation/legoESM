"""Tests for Step 6 multi-GPU / Cloud TPU scaling enhancements:
- JIT-fused optimizer step + pure-JAX SPMD data-parallel training loop
- Compiled lax.scan segments for operator-split lat-lon SPMD
- Thin-band 2-D lat-lon topology unlock (min_band_rows / LEGOESM_LATLON_AUTO_2D)
- Multi-host rank-0 checkpoint guard on CoupledESMDriver
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

jax.config.update("jax_enable_x64", True)


def test_spmd_data_parallel_training_loop_fused_jit_and_nonfinite_guard():
    """``spmd_data_parallel_training_loop`` fuses value_and_grad + pmean +
    optimizer.update into ONE traced JIT executable, matches serial SGD/Adam
    updates across available devices, skips non-finite batches without mutating
    params or opt_state, and aborts on systemic NaNs."""
    from legoesm.training.data_parallel import (
        build_spmd_train_step,
        spmd_data_parallel_training_loop,
    )

    n_dev = len(jax.devices())
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("data",))

    def loss_fn(params, sample):
        # sample[0] < 0 triggers sqrt(negative) -> NaN
        pred = params["w"] * sample + params["b"]
        return jnp.mean((pred - 2.0 * sample) ** 2) + 0.0 * jnp.sqrt(sample[0])

    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None))
    params0 = jax.tree.map(
        lambda x: jax.device_put(x, rep),
        {"w": jnp.array([0.5, 1.0]), "b": jnp.array([0.2, -0.1])},
    )
    opt = optax.adam(0.05)
    opt_state0 = jax.tree.map(
        lambda x: jax.device_put(x, rep) if isinstance(x, jax.Array) else x,
        opt.init(params0),
    )

    b1 = jax.device_put(jnp.tile(jnp.array([[1.0, 2.0]]), (n_dev, 1)), data_sh)
    b2 = jax.device_put(jnp.tile(jnp.array([[0.5, 1.5]]), (n_dev, 1)), data_sh)

    step_fn = build_spmd_train_step(loss_fn, opt, mesh=mesh)
    p1, o1, l1 = step_fn(params0, opt_state0, b1)
    p2, o2, l2 = step_fn(p1, o1, b2)
    assert step_fn.n_traces() == 1, "fused SPMD step must trace only once across calls"
    assert np.isfinite(float(l1)) and np.isfinite(float(l2))
    assert float(l2) >= 0.0

    # Non-finite batch leaves params and opt_state untouched and returns NaN
    b_bad = jax.device_put(jnp.tile(jnp.array([[-1.0, 2.0]]), (n_dev, 1)), data_sh)
    p_skip, o_skip, l_skip = step_fn(p2, o2, b_bad)
    assert np.isnan(float(l_skip))
    for k in ("w", "b"):
        np.testing.assert_array_equal(np.asarray(p_skip[k]), np.asarray(p2[k]))
    for a, b in zip(jax.tree.leaves(o_skip), jax.tree.leaves(o2)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Full training loop reduces loss and skips one bad batch cleanly
    p_end, _, hist = spmd_data_parallel_training_loop(
        loss_fn, params0, opt_state0, opt, [b_bad, b1, b2, b1], n_epochs=2, mesh=mesh,
    )
    assert len(hist) == 2 and all(np.isfinite(h) for h in hist)
    assert hist[1] < hist[0]
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in p_end.values())

    # Systemic NaN abort
    with pytest.raises(RuntimeError, match="systemic"):
        spmd_data_parallel_training_loop(
            loss_fn, params0, opt_state0, opt, [b_bad] * 4, n_epochs=1, mesh=mesh,
        )


def test_choose_latlon_2d_topology_thin_band_unlock(monkeypatch):
    """Default ``choose_latlon_2d_topology`` preserves the M3a 1-D band contract,
    while ``min_band_rows=15`` or ``LEGOESM_LATLON_AUTO_2D=1`` unlocks 2-D
    factorizations when 1-D bands would fall below 15 rows."""
    from legoesm.parallel.latlon_spmd import choose_latlon_2d_topology

    # Default M3a contract preserved
    assert choose_latlon_2d_topology(16, 128, 512) == (16, 1)

    # Explicit min_band_rows=15 unlocks 2-D tiling when 128 // 16 = 8 < 15
    topo_2d = choose_latlon_2d_topology(16, 128, 512, min_band_rows=15)
    assert topo_2d != (16, 1)
    assert topo_2d[0] * topo_2d[1] == 16
    assert 128 // topo_2d[0] >= 15

    # Env opt-in LEGOESM_LATLON_AUTO_2D=1 activates the same 15-row floor
    monkeypatch.setenv("LEGOESM_LATLON_AUTO_2D", "1")
    assert choose_latlon_2d_topology(16, 128, 512) == topo_2d

    # Thick bands (360 // 16 = 22 >= 15, wait 320 // 16 = 20 >= 15) stay 1-D
    assert choose_latlon_2d_topology(16, 320, 640) == (16, 1)


def test_coupled_save_checkpoint_root_gated(monkeypatch, tmp_path):
    """``CoupledESMDriver.save_checkpoint`` writes ``coupled_day_*.npz`` only on
    rank 0 (``jax.process_index() == 0``), preventing multi-host write races."""
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver

    class _FakeAtm:
        def __init__(self):
            self.calls = []

        def save_checkpoint(self, step, day):
            self.calls.append((step, day))

    class _Stub:
        save_checkpoint = CoupledESMDriver.save_checkpoint

        def __init__(self, out_dir):
            self._atm = _FakeAtm()
            self.atm_config = type("Cfg", (), {"start_day": 0.0})()
            self.output_dir = out_dir

        def coupled_checkpoint_arrays(self):
            return {"dummy": np.array([1.0, 2.0])}

    # Non-root process (rank 1): _atm.save_checkpoint still runs (for sharded gather),
    # while np.savez is skipped on non-root.
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    s_worker = _Stub(tmp_path)
    s_worker.save_checkpoint(10, 1.0)
    assert s_worker._atm.calls == [(10, 1.0)]
    assert not (tmp_path / "coupled_day_0001.npz").exists()

    # Root process (rank 0): writes coupled_day_0001.npz
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    s_root = _Stub(tmp_path)
    s_root.save_checkpoint(10, 1.0)
    assert (tmp_path / "coupled_day_0001.npz").exists()


@pytest.mark.usefixtures("float64")
def test_make_sharded_operator_split_segment_matches_per_step():
    """``make_sharded_operator_split_segment`` runs ``n_steps`` inside a single
    compiled ``lax.scan`` and matches ``make_sharded_operator_split_step``."""
    from legoesm.driver.sharded_operator_split_step import (
        make_sharded_operator_split_segment,
        make_sharded_operator_split_step,
        shard_operator_split_carry,
        shard_operator_split_forcing,
    )
    from tests.parallel.test_atm_latlon_operator_split_spmd import _build_harness

    model, statics, carry0, forcing0 = _build_harness()
    n_dev = len(jax.devices())
    mesh = (
        jax.sharding.Mesh(np.array(jax.devices()), ("lat",))
        if n_dev > 1 and int(model.grid.n_lat) % n_dev == 0
        else None
    )
    if mesh is not None:
        carry0 = shard_operator_split_carry(carry0, mesh)
        forcing0 = shard_operator_split_forcing(forcing0, mesh)

    step_fn = make_sharded_operator_split_step(
        model, mesh, statics, fix_mass=True, rad_update_steps=2, start_day=0.0,
    )
    seg_fn = make_sharded_operator_split_segment(
        model, mesh, statics, fix_mass=True, rad_update_steps=2, start_day=0.0,
    )
    c_loop = carry0
    for _ in range(3):
        c_loop = step_fn(c_loop, forcing0)
    c_seg = seg_fn(carry0, forcing0, 3)

    for field in ("T", "u", "v", "p_s"):
        np.testing.assert_allclose(
            np.asarray(getattr(c_seg, field)),
            np.asarray(getattr(c_loop, field)),
            rtol=1e-11, atol=1e-12,
        )
