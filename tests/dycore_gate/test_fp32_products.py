"""What only a GPU does to single precision, seen in the trace of a step.

NVIDIA GPUs from Ampere on compute a plain fp32 matrix product in TF32 (10-bit
mantissa).  Every probe run refuses one while it traces the step; the spectral
transforms are matrix products on GPUs only, so they are traced that way here.
A GPU also skips a cast to fp32 whose result is widened again, so a step that
measures what its rounding dropped must round with ``round_to``.
"""
import jax
import jax.numpy as jnp
import pytest

from legoesm.core.precision import round_to
from scripts.matrix.conservation_probes import (
    dropped_roundings, fp64_share, refuse_reduced_products, run_probe)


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


def _split(rounded, through=lambda x: x):
    def step(x):
        new = through(rounded(x.astype(jnp.float64) * 1.1))
        return new, (x.astype(jnp.float64) * 1.1 - new.astype(jnp.float64)).astype(jnp.float32)
    return step


@pytest.mark.parametrize("step, found", [
    (_split(lambda y: y.astype(jnp.float32)), 1),
    (_split(jax.jit(lambda y: y.astype(jnp.float32)), lambda x: x[None]), 1),
    (_split(lambda y: round_to(y, jnp.float32)), 0),
    (_split(lambda y: jax.lax.reduce_precision(y, 11, 40).astype(jnp.float32)), 1),
    # widened only, or kept only: one number, whichever way it is rounded
    (lambda x: _split(lambda y: y.astype(jnp.float32))(x)[1], 0),
    (lambda x: (x.astype(jnp.float64) * 1.1).astype(jnp.float32), 0),
    (lambda x: _split(lambda y: y.astype(jnp.float32))(x)[0], 0)])   # rest unused
def test_a_rounding_a_gpu_may_skip_is_refused(step, found):
    x = jnp.ones(3, jnp.float32)
    assert len(dropped_roundings(jax.make_jaxpr(step)(x).jaxpr)) == found
    looped = jax.make_jaxpr(lambda x: jax.lax.scan(lambda c, _: (c, step(c)), x, length=2))(x)
    assert len(dropped_roundings(looped.jaxpr)) == found
    if found:
        with pytest.raises(RuntimeError, match="round_to"):
            fp64_share(step, x)


def test_a_probe_run_reports_the_rounding(monkeypatch):
    from legoesm.ocean import tracer_remainder
    monkeypatch.setattr(tracer_remainder, "round_to", lambda x, dtype: x.astype(dtype))
    jax.clear_caches()
    result = run_probe("ocean_mpas", "fp32", n_steps=1)
    assert result.status == "ERROR" and "tracer_remainder.py" in result.notes, result.notes
