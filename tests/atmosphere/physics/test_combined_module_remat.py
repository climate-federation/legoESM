"""The per-module remat of the combined physics passes only array keyword
leaves through ``jax.checkpoint``; Python flags, callables and strings in a
module's keyword arguments stay static, so a module may branch on them."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.combined import _remat_module

jax.config.update("jax_enable_x64", True)


def _module(state, grid, sigma_coord, phys_state=None, forcing=None):
    # a Python branch on a forcing flag and a callable in the forcing dict:
    # both would fail as jax.checkpoint arguments
    scale = forcing["scale"]() if forcing["use_scale"] else 1.0
    return jnp.sum(jnp.sin(state) * forcing["x"]) * scale * sigma_coord


def _kw():
    return dict(phys_state={"metadata": "held", "carry": jnp.arange(3.0)},
                forcing={"use_scale": True, "scale": lambda: 2.0,
                         "x": jnp.linspace(1.0, 2.0, 4)})


def test_remat_module_keeps_non_array_kwargs_static():
    state = jnp.linspace(0.1, 0.4, 4)
    plain = _module(state, None, 0.5, **_kw())
    wrapped = _remat_module(_module)
    assert float(wrapped(state, None, 0.5, **_kw())) == float(plain)
    g_plain = jax.grad(lambda s: _module(s, None, 0.5, **_kw()))(state)
    g_wrapped = jax.grad(lambda s: wrapped(s, None, 0.5, **_kw()))(state)
    np.testing.assert_array_equal(np.asarray(g_wrapped), np.asarray(g_plain))
    jaxpr = jax.make_jaxpr(lambda s: wrapped(s, None, 0.5, **_kw()))(state)
    assert any(e.primitive.name in ("checkpoint", "remat", "remat2")
               for e in jaxpr.jaxpr.eqns)


def test_every_kwarg_through_checkpoint_would_fail():
    """Non-vacuity: the previous form, every keyword leaf as a checkpoint
    argument, cannot run this module."""
    state = jnp.linspace(0.1, 0.4, 4)

    def old(s, kw):
        return jax.checkpoint(lambda s_, k: _module(s_, None, 0.5, **k))(s, kw)
    with pytest.raises((TypeError, jax.errors.TracerBoolConversionError)):
        jax.grad(lambda s: old(s, _kw()))(state)
