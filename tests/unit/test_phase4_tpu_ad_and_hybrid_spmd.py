"""Phase 4 tests: TPU fp32 hardening and SPMD training steps.

Verifies:
1. TPU/fp32 precision safety: ``semi_implicit`` matrices emit pure
   ``float32`` when ``supports_float64()`` is False (Cloud TPU / MPS) and
   ``float64`` when x64 + native float64 are enabled.
2. ``build_spmd_train_step`` with fused ``n_accum > 1`` microbatch
   accumulation and ``donate=True``: exact parity with the serial full-batch
   SGD update, single trace, ``batched_sample`` reusability, and all-rank NaN
   skip agreement.
3. ``create_hybrid_mesh`` + ``build_hybrid_spmd_train_step`` on a 2-D
   ``(data=2, spatial=2)`` mesh: exact parity with the serial SGD reference
   and identical parameters on every device for ``spatial_grad_reduce`` in
   ``{'mean', 'sum', 'none'}`` (``'none'`` with an all-gathered and with a
   ``psum``-reduced loss), and global 2-D NaN skip agreement.

The GenBE zero-eigenvalue gradient guard is tested in ``tests/da/test_gen_be.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from legoesm import constants
from legoesm.core.conservation import conservation_accumulator
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.timestepping.semi_implicit import (
    compute_Gamma_matrix,
    compute_tau_matrix,
    precompute_si_matrices,
)
from legoesm.training.data_parallel import (
    build_hybrid_spmd_train_step,
    build_spmd_train_step,
    create_hybrid_mesh,
)


class TestTpuFp32PrecisionHardening:
    def test_semi_implicit_respects_tpu_no_float64(self):
        jax.config.update("jax_enable_x64", True)
        sigma = create_sigma_coordinate(n_levels=4)

        # Native fp64 backend -> float64 matrices
        tau_64 = compute_tau_matrix(sigma, T_ref=300.0)
        assert tau_64.dtype == jnp.float64

        # Simulated Cloud TPU (supports_float64() == False) -> pure float32
        with mock.patch(
            "legoesm.runtime.backend.supports_float64", return_value=False
        ):
            assert conservation_accumulator() == jnp.float32
            # Use the simulated backend's fp32 coordinate inputs.
            sigma = create_sigma_coordinate(n_levels=4, dtype=jnp.float32)
            tau_32 = compute_tau_matrix(sigma, T_ref=300.0)
            gamma_32 = compute_Gamma_matrix(sigma, T_ref=300.0, tau=tau_32)
            grid_stub = SimpleNamespace(n_max=8, radius=constants.R_earth)
            si_32 = precompute_si_matrices(
                grid_stub, sigma, T_ref=300.0, dt=600.0,
            )
            assert tau_32.dtype == jnp.float32
            assert gamma_32.dtype == jnp.float32
            assert si_32.si_matrices.dtype == jnp.float32
            assert si_32.eigenvalues.dtype == jnp.float32
            assert jnp.all(jnp.isfinite(si_32.si_matrices))


class TestSpmdGradAccumAndDonate:
    def test_fused_grad_accum_and_donate_matches_serial_and_skips_nan(self):
        devs = jax.devices()
        if len(devs) < 4:
            pytest.skip("requires >= 4 JAX devices")

        jax.config.update("jax_enable_x64", True)
        mesh = Mesh(np.array(devs[:4]), ("data",))
        opt = optax.sgd(1e-2)   # update IS the gradient (Adam step 1 hides scale)

        def loss_fn(params, sample):
            x, y = sample
            pred = x @ params["w"] + params["b"]
            return jnp.mean((pred - y) ** 2)

        rng = np.random.default_rng(7)
        params0 = {
            "w": jnp.asarray(rng.standard_normal((3, 2)), dtype=jnp.float64),
            "b": jnp.asarray(rng.standard_normal((2,)), dtype=jnp.float64),
        }
        opt_state0 = opt.init(params0)

        n_dev, n_acc = 4, 3
        xs = jnp.asarray(rng.standard_normal((n_dev, n_acc, 5, 3)), dtype=jnp.float64)
        ys = jnp.asarray(rng.standard_normal((n_dev, n_acc, 5, 2)), dtype=jnp.float64)

        # Serial reference: average gradient across all 4 * 3 = 12 microbatches
        vg = jax.value_and_grad(loss_fn)
        all_losses, all_grads = [], []
        for d in range(n_dev):
            for m in range(n_acc):
                li, gi = vg(params0, (xs[d, m], ys[d, m]))
                all_losses.append(li)
                all_grads.append(gi)
        ref_loss = sum(all_losses) / len(all_losses)
        ref_grad = jax.tree.map(
            lambda *gs: sum(gs) / len(gs), *all_grads,
        )
        upd_ref, opt_ref = opt.update(ref_grad, opt_state0, params0)
        params_ref = optax.apply_updates(params0, upd_ref)

        step_fn = build_spmd_train_step(
            loss_fn, opt, mesh=mesh, n_accum=n_acc, donate=True,
        )
        rep = NamedSharding(mesh, P())
        sh_data = NamedSharding(mesh, P("data", None, None, None))
        p_sh = jax.tree.map(lambda a: jax.device_put(a, rep), params0)
        o_sh = jax.tree.map(lambda a: jax.device_put(a, rep), opt_state0)
        batch_sh = (jax.device_put(xs, sh_data), jax.device_put(ys, sh_data))

        p_new, o_new, loss_new = step_fn(p_sh, o_sh, batch_sh)
        np.testing.assert_allclose(
            float(loss_new), float(ref_loss), rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(p_new["w"]), np.asarray(params_ref["w"]), rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(p_new["b"]), np.asarray(params_ref["b"]), rtol=1e-12, atol=1e-12,
        )
        assert step_fn.n_traces() == 1

        # Re-use the exact same batch_sh on a second step: confirms donate=True
        # donated params/opt_state only and did NOT invalidate batched_sample!
        p_new2, o_new2, loss_new2 = step_fn(p_new, o_new, batch_sh)
        assert jnp.isfinite(loss_new2)
        assert step_fn.n_traces() == 1

        # Non-vacuous control: NaN in ONE microbatch on ONE rank skips ALL ranks
        xs_bad = xs.at[2, 1, 0, 0].set(jnp.nan)
        batch_bad = (jax.device_put(xs_bad, sh_data), jax.device_put(ys, sh_data))
        p_before = jax.tree.map(np.asarray, p_new2)
        p_skip, _, loss_skip = step_fn(p_new2, o_new2, batch_bad)
        assert np.isnan(float(loss_skip))
        np.testing.assert_array_equal(np.asarray(p_skip["w"]), p_before["w"])
        np.testing.assert_array_equal(np.asarray(p_skip["b"]), p_before["b"])


class TestSpmdReductionDoesNotOverflow:
    """Finite fp32 gradients of 2e38 on every microbatch and every device
    average to 2e38 but sum to inf: the update must use the representable
    mean.  The loss is float64 while the only parameter is float32: the
    reported loss keeps the loss dtype, not the parameter's."""

    @staticmethod
    def _loss_fn(params, x):
        return (params["p"] * x).astype(jnp.float64)

    def _check(self, step_fn, xs, mesh):
        jax.config.update("jax_enable_x64", True)
        opt_state = optax.sgd(1e-30).init({"p": jnp.zeros((), jnp.float32)})
        params0 = {"p": jnp.zeros((), dtype=jnp.float32)}
        rep = NamedSharding(mesh, P())
        p_new, _, loss = step_fn(
            jax.tree.map(lambda a: jax.device_put(a, rep), params0),
            jax.tree.map(lambda a: jax.device_put(a, rep), opt_state), xs)
        assert loss.dtype == jnp.float64
        assert np.isfinite(float(p_new["p"]))
        np.testing.assert_allclose(float(p_new["p"]), -2.0e8, rtol=1e-6)

    def test_data_parallel_with_accumulation(self):
        jax.config.update("jax_enable_x64", True)
        if len(jax.devices()) < 2:
            pytest.skip("requires >= 2 JAX devices")
        mesh = Mesh(np.array(jax.devices()[:2]), ("data",))
        step_fn = build_spmd_train_step(
            self._loss_fn, optax.sgd(1e-30), mesh=mesh, n_accum=2)
        xs = jax.device_put(jnp.full((2, 2), 2e38, dtype=jnp.float32),
                            NamedSharding(mesh, P("data", None)))
        self._check(step_fn, xs, mesh)

    @pytest.mark.parametrize("reduce_mode", ["mean", "none"])
    def test_hybrid(self, reduce_mode):
        jax.config.update("jax_enable_x64", True)
        if len(jax.devices()) < 4:
            pytest.skip("requires >= 4 JAX devices")
        mesh = create_hybrid_mesh(2, 2, devices=jax.devices()[:4])
        step_fn = build_hybrid_spmd_train_step(
            self._loss_fn, optax.sgd(1e-30), mesh,
            spatial_grad_reduce=reduce_mode)
        xs = jax.device_put(jnp.full((2,), 2e38, dtype=jnp.float32),
                            NamedSharding(mesh, P("data")))
        self._check(step_fn, xs, mesh)

    def test_hybrid_sum_overflow_skips_update_on_every_device(self):
        """Spatial SUM of four finite 2e38 fp32 gradients is not
        representable: the step must skip (NaN loss) and leave params and
        optimizer state unchanged on every device."""
        jax.config.update("jax_enable_x64", True)
        if len(jax.devices()) < 4:
            pytest.skip("requires >= 4 JAX devices")
        mesh = create_hybrid_mesh(2, 2, devices=jax.devices()[:4])
        opt = optax.adam(1e-3)
        step_fn = build_hybrid_spmd_train_step(
            self._loss_fn, opt, mesh, spatial_grad_reduce="sum")
        params0 = {"p": jnp.zeros((), dtype=jnp.float32)}
        opt_state0 = opt.init(params0)
        rep = NamedSharding(mesh, P())
        xs = jax.device_put(jnp.full((2,), 2e38, dtype=jnp.float32),
                            NamedSharding(mesh, P("data")))
        p_new, o_new, loss = step_fn(
            jax.tree.map(lambda a: jax.device_put(a, rep), params0),
            jax.tree.map(lambda a: jax.device_put(a, rep), opt_state0), xs)
        assert np.isnan(float(loss))
        for new, old in ((p_new, params0), (o_new, opt_state0)):
            for a, b in zip(jax.tree.leaves(new), jax.tree.leaves(old)):
                for shard in a.addressable_shards:
                    np.testing.assert_array_equal(np.asarray(shard.data), np.asarray(b))


class TestHybrid2DSpmdTraining:
    @pytest.mark.parametrize("reduce_mode", ["mean", "sum", "none", "none_psum"])
    def test_hybrid_2d_data_spatial_matches_serial_and_skips_nan(self, reduce_mode):
        devs = jax.devices()
        if len(devs) < 4:
            pytest.skip("requires >= 4 JAX devices")

        jax.config.update("jax_enable_x64", True)
        mesh = create_hybrid_mesh(2, 2, devices=devs[:4])
        # plain SGD: the update IS the gradient, so a mis-scaled or per-shard
        # divergent gradient shows up (first-step Adam normalizes it away)
        opt = optax.sgd(1e-2)

        rng = np.random.default_rng(13)
        params0 = {
            "w": jnp.asarray(rng.standard_normal((3, 2)), dtype=jnp.float64),
            "b": jnp.asarray(rng.standard_normal((2,)), dtype=jnp.float64),
        }
        opt_state0 = opt.init(params0)

        # (n_data=2, n_lat=6, n_lon=4, n_feat=3) -> each spatial shard owns 3 lat rows
        xs = jnp.asarray(rng.standard_normal((2, 6, 4, 3)), dtype=jnp.float64)
        ys = jnp.asarray(rng.standard_normal((2, 6, 4, 2)), dtype=jnp.float64)

        if reduce_mode == "mean":
            def loss_fn(params, sample):
                x, y = sample
                return jnp.mean((x @ params["w"] + params["b"] - y) ** 2)

            def serial_loss(params, x_full, y_full):
                return jnp.mean((x_full @ params["w"] + params["b"] - y_full) ** 2)
        elif reduce_mode == "sum":
            def loss_fn(params, sample):
                x, y = sample
                return jnp.sum((x @ params["w"] + params["b"] - y) ** 2)

            def serial_loss(params, x_full, y_full):
                return jnp.sum((x_full @ params["w"] + params["b"] - y_full) ** 2)
        elif reduce_mode == "none_psum":
            # loss_fn all-reduces its local sum over the spatial axis: each
            # shard's gradient is n_spatial * its LOCAL gradient, which differs
            # per shard, so only a spatial mean recovers the global gradient.
            def loss_fn(params, sample):
                x, y = sample
                return jax.lax.psum(
                    jnp.sum((x @ params["w"] + params["b"] - y) ** 2), "spatial")

            def serial_loss(params, x_full, y_full):
                return jnp.sum((x_full @ params["w"] + params["b"] - y_full) ** 2)
        else:
            # loss_fn gathers the full spatial field so every spatial shard
            # already computes the identical full-domain loss and gradient.
            def loss_fn(params, sample):
                x, y = sample
                x_all = jax.lax.all_gather(x, "spatial", axis=0, tiled=True)
                y_all = jax.lax.all_gather(y, "spatial", axis=0, tiled=True)
                return jnp.sum((x_all @ params["w"] + params["b"] - y_all) ** 2)

            def serial_loss(params, x_full, y_full):
                return jnp.sum((x_full @ params["w"] + params["b"] - y_full) ** 2)

        # Serial reference over the 2 data samples (full spatial domain each)
        vg_ref = jax.value_and_grad(serial_loss)
        l0, g0 = vg_ref(params0, xs[0], ys[0])
        l1, g1 = vg_ref(params0, xs[1], ys[1])
        ref_loss = 0.5 * (l0 + l1)
        ref_grad = jax.tree.map(lambda a, b: 0.5 * (a + b), g0, g1)
        upd_ref, _ = opt.update(ref_grad, opt_state0, params0)
        params_ref = optax.apply_updates(params0, upd_ref)

        step_fn = build_hybrid_spmd_train_step(
            loss_fn,
            opt,
            mesh,
            spatial_grad_reduce=reduce_mode.removesuffix("_psum"),
            batch_spatial_axis=1,
            donate=True,
        )
        rep = NamedSharding(mesh, P())
        sh_2d = NamedSharding(mesh, P("data", "spatial", None, None))
        p_sh = jax.tree.map(lambda a: jax.device_put(a, rep), params0)
        o_sh = jax.tree.map(lambda a: jax.device_put(a, rep), opt_state0)
        batch_sh = (jax.device_put(xs, sh_2d), jax.device_put(ys, sh_2d))

        p_new, o_new, loss_new = step_fn(p_sh, o_sh, batch_sh)
        np.testing.assert_allclose(
            float(loss_new), float(ref_loss), rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(p_new["w"]), np.asarray(params_ref["w"]), rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(p_new["b"]), np.asarray(params_ref["b"]), rtol=1e-12, atol=1e-12,
        )
        for k in ("w", "b"):   # replicated params must agree on every device
            shards = [np.asarray(sh.data) for sh in p_new[k].addressable_shards]
            for sh in shards[1:]:
                np.testing.assert_allclose(sh, shards[0], rtol=1e-12, atol=1e-12)

        # Non-vacuous control: NaN on one (data=1, spatial=1) shard skips all 4 devices
        xs_bad = xs.at[1, 4, 0, 0].set(jnp.nan)
        batch_bad = (jax.device_put(xs_bad, sh_2d), jax.device_put(ys, sh_2d))
        p_before = jax.tree.map(np.asarray, p_new)
        p_skip, _, loss_skip = step_fn(p_new, o_new, batch_bad)
        assert np.isnan(float(loss_skip))
        np.testing.assert_array_equal(np.asarray(p_skip["w"]), p_before["w"])
        np.testing.assert_array_equal(np.asarray(p_skip["b"]), p_before["b"])
