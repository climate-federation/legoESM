"""Tests for FV3DuoDynamicsModel.make_segment_fn (fused scan + sticky nsplt guard)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
    FV3DuoConfig,
    FV3DuoDynamicsModel,
    ORACLE_DAMPING,
)
from legoesm.grids.factory import create_fv3_duo_grid


def _build_small_fv3():
    grid = create_fv3_duo_grid(8)
    cfg = FV3DuoConfig(**ORACLE_DAMPING, km=5)
    model = FV3DuoDynamicsModel(grid, cfg)
    state = model.dcmip16_initial_state()
    return model, state


def test_fv3_duo_segment_parity_conservation_and_omga_none():
    """Verify compiled segment matches sequential step() bit-closely (including
    tracers q and omga=None normalization), preserves total column mass to
    roundoff, and supports donate_state=True."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        model, state0 = _build_small_fv3()
        dt = 60.0
        n_steps = 3

        # Start with omga=None (accepted by step()) to verify step-0 carry normalization.
        state_in = {**state0, "omga": None}

        ref = state_in
        for _ in range(n_steps):
            ref = model.step(ref, dt)

        seg = model.make_segment_fn(n_steps=n_steps, dt=dt, donate_state=False)
        got = seg(state_in)

        for key in ("pt", "delp", "u", "v"):
            np.testing.assert_allclose(
                np.asarray(got["state"][key]),
                np.asarray(ref["state"][key]),
                rtol=1e-14,
                atol=1e-14,
            )
        np.testing.assert_allclose(
            np.asarray(got["press"]["ps"]),
            np.asarray(ref["press"]["ps"]),
            rtol=1e-14,
            atol=1e-14,
        )
        assert len(got["q"]) == len(ref["q"])
        for q_got, q_ref in zip(got["q"], ref["q"]):
            np.testing.assert_allclose(
                np.asarray(q_got), np.asarray(q_ref), rtol=1e-14, atol=1e-14
            )
        assert got["omga"] is not None

        # Total column mass conservation (RULE 0): sum(delp * area) over compute window
        ng, n = model.grid.ng, model.grid.n
        ci = slice(ng, ng + n)
        area = np.stack([
            np.asarray(model.grid.ctx_np["gs6"][f]["area"][ci, ci])
            for f in range(6)
        ])
        mass_init = float(
            np.sum(np.asarray(state0["state"]["delp"])[:, ci, ci, :] * area[..., None])
        )
        mass_final = float(
            np.sum(np.asarray(got["state"]["delp"])[:, ci, ci, :] * area[..., None])
        )
        np.testing.assert_allclose(mass_final, mass_init, rtol=1e-13, atol=1e-10)

        # Forward-only donate_state=True on a fresh copy produces identical result
        state_copy = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), state0)
        seg_donate = model.make_segment_fn(n_steps=n_steps, dt=dt, donate_state=True)
        got_d = seg_donate(state_copy)
        np.testing.assert_allclose(
            np.asarray(got_d["state"]["pt"]),
            np.asarray(got["state"]["pt"]),
            rtol=1e-14,
            atol=1e-14,
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_fv3_duo_segment_sticky_nsplt_guard_step0_only(monkeypatch):
    """Non-vacuity tripwire: plant nsplt_exceeded=True on step 0 ONLY while
    subsequent steps return False. A last-step-only check would miss this;
    the sticky OR guard MUST raise ValueError."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        model, state0 = _build_small_fv3()
        orig_step = model._step_fn
        pt0 = state0["state"]["pt"]

        def _planted_step0_overflow(st, press, q, bdt, omga, nh):
            out = dict(orig_step(st, press, q, bdt, omga, nh))
            # True ONLY on step 0 (before pt evolves); False on step 1+.
            is_step0 = jnp.all(st["pt"] == pt0)
            out["nsplt_exceeded"] = is_step0
            out["nsplt"] = jnp.where(
                is_step0,
                jnp.full((model.config.km,), 999, dtype=jnp.int32),
                jnp.ones((model.config.km,), dtype=jnp.int32),
            )
            return out

        monkeypatch.setattr(model, "_step_fn", _planted_step0_overflow)
        seg = model.make_segment_fn(n_steps=3, dt=60.0)
        with pytest.raises(ValueError, match="NSPLT_MAX"):
            seg(state0)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_fv3_duo_segment_raw_differentiable():
    """Verify segment.raw supports reverse-mode jax.grad with finite nonzero gradients."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        model, state0 = _build_small_fv3()
        seg = model.make_segment_fn(n_steps=2, dt=60.0, donate_state=False)

        def _loss(pt_in):
            st_in = {**state0, "state": {**state0["state"], "pt": pt_in}}
            final_st, _exc, _ns, _pre = seg.raw(st_in)
            return jnp.sum(final_st["state"]["pt"] ** 2)

        val, grad_pt = jax.jit(jax.value_and_grad(_loss))(state0["state"]["pt"])
        assert np.isfinite(float(val))
        g_np = np.asarray(grad_pt)
        assert np.all(np.isfinite(g_np))
        assert float(np.max(np.abs(g_np))) > 0.0
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_fv3_duo_segment_omega_diag_preserves_last_pre_remap():
    """Verify omega_diag=True preserves the final step's last_pre_remap."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        grid = create_fv3_duo_grid(8)
        cfg = FV3DuoConfig(**ORACLE_DAMPING, km=5, omega_diag=True)
        model = FV3DuoDynamicsModel(grid, cfg)
        state0 = model.dcmip16_initial_state()
        dt = 60.0

        ref = model.step(model.step(state0, dt), dt)
        ref_pre = model.last_pre_remap
        assert ref_pre is not None

        model.last_pre_remap = None
        seg = model.make_segment_fn(n_steps=2, dt=dt)
        got = seg(state0)
        assert model.last_pre_remap is not None
        for leaf_g, leaf_r in zip(
            jax.tree_util.tree_leaves(model.last_pre_remap),
            jax.tree_util.tree_leaves(ref_pre),
        ):
            np.testing.assert_allclose(
                np.asarray(leaf_g), np.asarray(leaf_r), rtol=1e-14, atol=1e-14
            )
        np.testing.assert_allclose(
            np.asarray(got["state"]["pt"]),
            np.asarray(ref["state"]["pt"]),
            rtol=1e-14,
            atol=1e-14,
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_fv3_duo_segment_validation_guards():
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        model, state0 = _build_small_fv3()
        with pytest.raises(ValueError, match="n_steps must be >= 1"):
            model.make_segment_fn(n_steps=0, dt=60.0)
        with pytest.raises(ValueError, match="dt must be > 0"):
            model.make_segment_fn(n_steps=2, dt=0.0)

        seg = model.make_segment_fn(n_steps=2, dt=60.0)
        bad_state = dict(state0)
        bad_state["state"] = {
            **state0["state"],
            "pt": state0["state"]["pt"].astype(jnp.float32),
        }
        with pytest.raises(TypeError, match="storage_dtype"):
            seg(bad_state)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
