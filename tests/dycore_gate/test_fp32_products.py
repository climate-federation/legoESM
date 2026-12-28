"""Single-precision products of the cores ask for full precision.

NVIDIA GPUs from Ampere on compute a plain fp32 matrix product in TF32 (10-bit
mantissa).  Every probe run refuses one while it traces the step; the spectral
transforms are matrix products on GPUs only, so they are traced that way here.
"""
import jax
import jax.numpy as jnp
import pytest

from scripts.matrix.conservation_probes import refuse_reduced_products, run_probe


@pytest.mark.parametrize("name", ["sw_spectral", "pe_spectral", "pe_speedy",
                                  "nh_spectral", "ocean_spectral"])
def test_the_gpu_form_of_the_transforms_asks_for_full_precision(name, monkeypatch):
    from legoesm.grids import gaussian
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")
    calls, contract = [], gaussian._legendre_contract
    monkeypatch.setattr(gaussian, "_legendre_contract",
                        lambda *a: (calls.append(1), contract(*a))[1])
    jax.clear_caches()              # a step traced before would not be traced again
    result = run_probe(name, "fp32", n_steps=1)
    assert result.status == "OK", result.notes
    assert calls


@pytest.mark.parametrize("dtype, options, refused", [
    (jnp.float32, {}, True), (jnp.complex64, {}, True),
    (jnp.float32, {"precision": "tensorfloat32"}, True),
    (jnp.float32, {"precision": "highest"}, False), (jnp.float64, {}, False)])
def test_a_plain_single_precision_product_is_refused(dtype, options, refused):
    a = jnp.ones((3, 3), dtype)
    step = jax.jit(lambda x: jnp.matmul(x, x, **options))
    with refuse_reduced_products():
        with refuse_reduced_products():
            pass                    # an inner check leaves the outer one on
        if refused:
            with pytest.raises(RuntimeError, match="precision='highest'"):
                step(a)
        else:
            step(a)
    jnp.matmul(a, a)                # the check ends with the block


def test_a_probe_run_reports_the_product(monkeypatch):
    from legoesm.grids import gaussian
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")
    monkeypatch.setattr(gaussian, "_legendre_contract",
                        lambda spec, m, f, bf16: jnp.einsum(spec, m, f))
    jax.clear_caches()
    result = run_probe("sw_spectral", "fp32", n_steps=1)
    assert result.status == "ERROR" and "TF32" in result.notes, result.notes
    assert "test_fp32_products.py" not in result.notes and "gaussian.py" in result.notes
