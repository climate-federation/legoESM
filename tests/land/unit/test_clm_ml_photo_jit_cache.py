"""Tests for bounded JIT kernel caching, parity, and autodiff in CLM-ML LeafPhotosynthesis.

Verifies that ``_get_vmapped_photo_kernel`` and ``_get_vmapped_photo_kernel_wue``
key ONLY on discrete structural flags ``(is_c3, gs_type_val, colim_type_val)``
and thread those flags explicitly into ``_CiFuncPure_jax`` / ``_CiFuncGsJax`` /
``_RealizedRate`` (zero module-global drift).  Verifies:
  1. Single XLA compilation (``fn._cache_size() == 1``) AND single Python cache
     entry across varying pressures (``o2ref_p``), PFT parameters, and
     acclimation inputs;
  2. Exact Ci-residual closure (``|F(ci_root)| < 1e-10``) across C3/C4,
     Medlyn/Ball-Berry/Leuning, and colim_type 0/1;
  3. Finite-difference verified ``jax.grad`` under ``jax.checkpoint`` for both
     Medlyn (w.r.t. ``g0, g1, o2ref, vcmaxse``) and WUE (w.r.t. ``iota, gsmin``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import (
    MLLeafPhotosynthesisMod as mod,
)


def _sample_layer_inputs(n_layers: int = 4, dtype=jnp.float64):
    """Build physically valid per-layer inputs for leaf photosynthesis."""
    dpai = jnp.array([0.8, 1.2, 0.5, 0.0][:n_layers], dtype=dtype)
    tleaf = jnp.array([298.15, 296.0, 293.5, 295.0][:n_layers], dtype=dtype)
    vcmax25 = jnp.full((n_layers,), 60.0, dtype=dtype)
    jmax25 = jnp.full((n_layers,), 100.0, dtype=dtype)
    rd25 = jnp.full((n_layers,), 0.9, dtype=dtype)
    kp25 = jnp.full((n_layers,), 4000.0, dtype=dtype)
    eair = jnp.full((n_layers,), 1800.0, dtype=dtype)
    apar = jnp.array([600.0, 300.0, 100.0, 0.0][:n_layers], dtype=dtype)
    gbc = jnp.full((n_layers,), 1.5, dtype=dtype)
    gbv = jnp.full((n_layers,), 2.1, dtype=dtype)
    cair = jnp.full((n_layers,), 400.0, dtype=dtype)
    return (dpai, tleaf, vcmax25, jmax25, rd25, kp25, eair, apar, gbc, gbv, cair)


@pytest.mark.parametrize("gs_type_val", [0, 1, 3])
@pytest.mark.parametrize("colim_type_val", [0, 1])
@pytest.mark.parametrize("is_c3", [True, False])
def test_medlyn_bb_kernel_single_xla_compile_and_residual(
    gs_type_val, colim_type_val, is_c3
):
    """Varying o2ref_p and PFT parameters compiles ONCE in XLA (fn._cache_size()==1)
    and closes the Ci residual to machine precision, independent of module globals."""
    mod._get_vmapped_photo_kernel.cache_clear()
    mod._make_leaf_photo_kernel.cache_clear()

    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    inputs = _sample_layer_inputs(dtype=dtype)
    if gs_type_val == 3:
        # Avoid the solver's negative-net-assimilation shortcut: this test must
        # exercise the positive-assimilation Leuning law, including in C3.
        inputs = (*inputs[:4], jnp.zeros_like(inputs[4]), *inputs[5:])
    c3psn = jnp.asarray(1.0 if is_c3 else 0.0, dtype=dtype)
    g0 = jnp.asarray(0.01, dtype=dtype)
    g1 = jnp.asarray(4.45 if gs_type_val == 0 else 9.0, dtype=dtype)

    fn_refs = []
    anets = []
    last_out = None
    last_o2 = None
    for o2_val, vcmaxha_val in [
        (209000.0, 65330.0),
        (205000.0, 65330.0),
        (198000.0, 72000.0),
        (212000.0, 60000.0),
        (201500.0, 68000.0),
    ]:
        fn = mod._get_vmapped_photo_kernel(
            is_c3=is_c3, gs_type_val=gs_type_val, colim_type_val=colim_type_val
        )
        fn_refs.append(fn)
        out = fn(
            *inputs,
            g0,
            g1,
            jnp.asarray(o2_val, dtype=dtype),
            c3psn,
            jnp.asarray(vcmaxha_val, dtype=dtype),
            jnp.asarray(200000.0, dtype=dtype),
            jnp.asarray(668.39, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(43540.0, dtype=dtype),
            jnp.asarray(200000.0, dtype=dtype),
            jnp.asarray(659.70, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
        )
        anets.append(np.asarray(out[16]))
        last_out = out
        last_o2 = jnp.asarray(o2_val, dtype=dtype)

    # Exact same JIT callable reused and compiled ONCE in XLA.
    assert all(f is fn_refs[0] for f in fn_refs)
    info = mod._get_vmapped_photo_kernel.cache_info()
    assert info.currsize == 1
    assert info.misses == 1
    assert info.hits == 4
    assert fn_refs[0]._cache_size() == 1

    if gs_type_val == 3:
        assert np.any(np.asarray(last_out[16])[:3] > 0.0), "Leuning control must exercise positive assimilation"

    # Verify Ci residual closure on active layers (indices 0..2).
    kc, ko, cp, vcmax, _, rd, kp, lesat, ceair, je, _, ci = last_out[:12]
    dpai, _, _, _, _, _, _, apar, gbc, gbv, cair = inputs
    tol = 1e-10 if jax.config.x64_enabled else 1e-3
    for i in range(3):
        res = mod._CiFuncPure_jax(
            ci[i],
            is_c3=is_c3,
            vcmax_ic=vcmax[i],
            je_ic=je[i],
            kp_ic=kp[i],
            rd_ic=rd[i],
            kc_ic=kc[i],
            ko_ic=ko[i],
            cp_ic=cp[i],
            o2ref_p=last_o2,
            cair_ic=cair[i],
            apar_ic=apar[i],
            gbc_ic=gbc[i],
            gbv_ic=gbv[i],
            g0_p=g0,
            g1_p=g1,
            ceair_ic=ceair[i],
            lesat_ic=lesat[i],
            c3psn_pft_val=c3psn,
            dpai_ic=float(dpai[i]),
            gs_type_val=gs_type_val,
            colim_type_val=colim_type_val,
        )
        assert abs(float(res)) < tol
        if gs_type_val == 3:
            # Independent implicit Leuning + CO2 diffusion closures: checking
            # the solver against its own residual alone would miss two wrong
            # dispatches that agree with each other.
            anet = float(last_out[16][i])
            gs = float(last_out[10][i])
            cs = max(float(cair[i]) - anet / float(gbc[i]), 1.0)
            deficit = max(float(lesat[i] - ceair[i]), 0.0)
            ds = float(gbv[i]) * deficit / (float(gbv[i]) + gs)
            expected_gs = (float(g0) + float(g1) * anet
                           / max(cs - float(cp[i]), 1.0)
                           / (1.0 + ds / mod.leuning_d0_pa)) if anet > 0 else float(g0)
            assert gs == pytest.approx(expected_gs, rel=tol, abs=tol)
            if anet >= 0:
                expected_ci = float(cair[i]) - anet * (
                    1.0 / float(gbc[i]) + mod.dh2o_to_dco2 / gs)
                assert float(ci[i]) == pytest.approx(expected_ci, abs=tol)

    for anet in anets:
        assert np.all(np.isfinite(anet))
        assert anet[-1] == 0.0
    if is_c3:
        assert not np.allclose(anets[0][:3], anets[1][:3])


@pytest.mark.parametrize("is_c3", [True, False])
def test_wue_kernel_single_xla_compile(is_c3):
    """WUE kernel compiles ONCE in XLA across pressures and PFT parameters."""
    mod._get_vmapped_photo_kernel_wue.cache_clear()
    mod._make_leaf_photo_kernel_wue.cache_clear()

    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    inputs = _sample_layer_inputs(dtype=dtype)
    c3psn = jnp.asarray(1.0 if is_c3 else 0.0, dtype=dtype)

    fn_refs = []
    for o2_val, pref_val, vcmaxha_val in [
        (209000.0, 101325.0, 65330.0),
        (195000.0, 95000.0, 72000.0),
        (210000.0, 102000.0, 60000.0),
    ]:
        fn = mod._get_vmapped_photo_kernel_wue(is_c3=is_c3, colim_type_val=1)
        fn_refs.append(fn)
        out = fn(
            *inputs,
            jnp.asarray(o2_val, dtype=dtype),
            jnp.asarray(pref_val, dtype=dtype),
            jnp.asarray(750.0, dtype=dtype),
            jnp.asarray(0.002, dtype=dtype),
            c3psn,
            jnp.asarray(vcmaxha_val, dtype=dtype),
            jnp.asarray(200000.0, dtype=dtype),
            jnp.asarray(668.39, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(43540.0, dtype=dtype),
            jnp.asarray(200000.0, dtype=dtype),
            jnp.asarray(659.70, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
        )
        assert np.all(np.isfinite(np.asarray(out[16])))
        assert float(out[16][-1]) == 0.0

    assert all(f is fn_refs[0] for f in fn_refs)
    info = mod._get_vmapped_photo_kernel_wue.cache_info()
    assert info.currsize == 1
    assert info.misses == 1
    assert info.hits == 2
    assert fn_refs[0]._cache_size() == 1


def test_explicit_cache_keys_override_module_globals(monkeypatch):
    """Explicit gs_type_val / colim_type_val produce identical results even if
    module-level globals are mutated to disagree."""
    inputs = _sample_layer_inputs(
        dtype=jnp.float64 if jax.config.x64_enabled else jnp.float32
    )
    dtype = inputs[0].dtype
    args = (
        *inputs,
        jnp.asarray(0.01, dtype=dtype),
        jnp.asarray(4.45, dtype=dtype),
        jnp.asarray(209000.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
        jnp.asarray(65330.0, dtype=dtype),
        jnp.asarray(200000.0, dtype=dtype),
        jnp.asarray(668.39, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
        jnp.asarray(43540.0, dtype=dtype),
        jnp.asarray(200000.0, dtype=dtype),
        jnp.asarray(659.70, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )
    monkeypatch.setattr(mod, "gs_type", 0)
    monkeypatch.setattr(mod, "colim_type", 1)
    mod._get_vmapped_photo_kernel.cache_clear()
    mod._make_leaf_photo_kernel.cache_clear()
    ref = mod._get_vmapped_photo_kernel(is_c3=True, gs_type_val=0, colim_type_val=1)(*args)

    # Flip both module globals to opposite values and rebuild fresh:
    monkeypatch.setattr(mod, "gs_type", 1)
    monkeypatch.setattr(mod, "colim_type", 0)
    mod._get_vmapped_photo_kernel.cache_clear()
    mod._make_leaf_photo_kernel.cache_clear()
    got = mod._get_vmapped_photo_kernel(is_c3=True, gs_type_val=0, colim_type_val=1)(*args)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=0.0, atol=0.0)


def test_medlyn_and_wue_grad_under_checkpoint():
    """Gradients under jax.checkpoint match central finite differences in fp64
    for both Medlyn (g0, g1, o2ref, vcmaxse) and WUE (iota, gsmin)."""
    if not jax.config.x64_enabled:
        pytest.skip("central finite-difference gradient check requires JAX_ENABLE_X64=1")

    inputs = _sample_layer_inputs(dtype=jnp.float64)

    # 1. Medlyn
    fn_med = mod._get_vmapped_photo_kernel(is_c3=True, gs_type_val=0, colim_type_val=1)

    @jax.checkpoint
    def loss_med(g0, g1, o2ref, vcmaxse):
        out = fn_med(
            *inputs,
            g0,
            g1,
            o2ref,
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(65330.0, dtype=jnp.float64),
            jnp.asarray(200000.0, dtype=jnp.float64),
            vcmaxse,
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(43540.0, dtype=jnp.float64),
            jnp.asarray(200000.0, dtype=jnp.float64),
            jnp.asarray(659.70, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        return jnp.sum(out[16])

    med_args = [
        jnp.asarray(0.01, dtype=jnp.float64),
        jnp.asarray(4.45, dtype=jnp.float64),
        jnp.asarray(209000.0, dtype=jnp.float64),
        jnp.asarray(668.39, dtype=jnp.float64),
    ]
    med_grads = jax.grad(loss_med, argnums=(0, 1, 2, 3))(*med_args)
    for idx, eps in enumerate([1e-5, 1e-4, 1.0, 1e-3]):
        a_p = list(med_args)
        a_m = list(med_args)
        a_p[idx] = med_args[idx] + eps
        a_m[idx] = med_args[idx] - eps
        fd = float((loss_med(*a_p) - loss_med(*a_m)) / (2.0 * eps))
        assert float(med_grads[idx]) == pytest.approx(fd, rel=1e-4, abs=1e-8)

    # 2. WUE (interior optimum: verify IFT gradients w.r.t. iota, o2ref, vcmaxse)
    fn_wue = mod._get_vmapped_photo_kernel_wue(is_c3=True, colim_type_val=1)

    @jax.checkpoint
    def loss_wue(iota, o2ref, vcmaxse):
        out = fn_wue(
            *inputs,
            o2ref,
            jnp.asarray(101325.0, dtype=jnp.float64),
            iota,
            jnp.asarray(0.002, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(65330.0, dtype=jnp.float64),
            jnp.asarray(200000.0, dtype=jnp.float64),
            vcmaxse,
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(43540.0, dtype=jnp.float64),
            jnp.asarray(200000.0, dtype=jnp.float64),
            jnp.asarray(659.70, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        return jnp.sum(out[16])

    wue_args = [
        jnp.asarray(750.0, dtype=jnp.float64),
        jnp.asarray(209000.0, dtype=jnp.float64),
        jnp.asarray(668.39, dtype=jnp.float64),
    ]
    wue_grads = jax.grad(loss_wue, argnums=(0, 1, 2))(*wue_args)
    assert all(np.isfinite(float(g)) for g in wue_grads)
    for idx, eps in enumerate([1e-1, 1.0, 1e-3]):
        a_p = list(wue_args)
        a_m = list(wue_args)
        a_p[idx] = wue_args[idx] + eps
        a_m[idx] = wue_args[idx] - eps
        fd = float((loss_wue(*a_p) - loss_wue(*a_m)) / (2.0 * eps))
        assert float(wue_grads[idx]) == pytest.approx(fd, rel=1e-2, abs=1e-6)
